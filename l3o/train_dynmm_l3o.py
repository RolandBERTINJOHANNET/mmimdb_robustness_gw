#!/usr/bin/env python3
"""
L3O DynMM: train DynMM (stage1 random-op, stage2 gated) on corrupted data for a
single label task, then freeze DynMM and train a fresh probe per eval task.
Outputs per train-task x eval-task F1 across num_corruptions buckets in one plot.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchmetrics.classification import F1Score
import matplotlib.pyplot as plt
from tqdm import tqdm

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PREFERRED_EMB_DIR = Path("./embeddings/corrupted_embeddings")

from probe_defaults import DEFAULT_GW_CKPT
from training_defaults import (
    DEFAULT_DYNMM_BATCH_SIZE,
    DEFAULT_DYNMM_DROPOUT,
    DEFAULT_DYNMM_EVAL_TAU,
    DEFAULT_DYNMM_LR,
    DEFAULT_DYNMM_SEED,
    DEFAULT_DYNMM_STAGE1_EPOCHS,
    DEFAULT_DYNMM_STAGE2_EPOCHS,
    DEFAULT_DYNMM_STEP_SIZE,
    DEFAULT_DYNMM_TAU0,
    DEFAULT_DYNMM_TAU_DECAY,
    DEFAULT_DYNMM_TAU_MIN,
    DEFAULT_DYNMM_WEIGHT_DECAY,
)
from probe_gw_latents import (
    build_label_map,
    build_model,
    infer_config_from_state_dict,
    load_embeddings,
    make_label_matrix,
    parse_config_from_name,
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _require_emb_dir(path: Path | None) -> Path:
    emb_dir = path or PREFERRED_EMB_DIR
    if not emb_dir.exists():
        raise FileNotFoundError(f"Embeddings dir not found: {emb_dir}")
    return emb_dir


def _split_label_indices(label_map: List[str], n_tasks: int) -> List[List[int]]:
    n = len(label_map)
    base = n // n_tasks
    rem = n % n_tasks
    splits: List[List[int]] = []
    start = 0
    for t in range(n_tasks):
        size = base + (1 if t < rem else 0)
        splits.append(list(range(start, start + size)))
        start += size
    return splits


def _parse_tasks(spec: str, n_tasks: int) -> List[int]:
    if not spec.strip():
        return list(range(n_tasks))
    out: List[int] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        idx = int(tok)
        if not (0 <= idx < n_tasks):
            raise ValueError(f"task index {idx} out of range [0..{n_tasks - 1}]")
        out.append(idx)
    return sorted(set(out))


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class ResMLPBlock(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.fc1(h)
        h = self.act(h)
        h = self.drop(h)
        h = self.fc2(h)
        return x + h


def make_mlp(in_dim: int, out_dim: int, n_layers: int, hidden: int, dropout: float) -> nn.Sequential:
    dims = [in_dim] + [hidden] * max(0, n_layers) + [out_dim]
    layers = []
    for idx in range(len(dims) - 1):
        layers.append(nn.Linear(dims[idx], dims[idx + 1]))
        if idx < len(dims) - 2:
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


def make_encoder(
    in_dim: int,
    out_dim: int,
    n_layers: int,
    hidden: int,
    dropout: float,
    arch: str,
) -> nn.Sequential:
    if arch == "mlp":
        return make_mlp(in_dim, out_dim, n_layers, hidden, dropout)
    if arch == "resmlp":
        layers = [nn.Linear(in_dim, out_dim), nn.GELU()]
        for _ in range(n_layers):
            layers.append(ResMLPBlock(out_dim, hidden, dropout))
        return nn.Sequential(*layers)
    raise ValueError(f"Unknown arch: {arch}")


class DynMMOps2(nn.Module):
    """Ops: sum, max, concat->Linear, v_only, t_only."""

    OPS = ("sum", "max", "concat", "v_only", "t_only")

    def __init__(self, dim: int):
        super().__init__()
        self.concat = nn.Linear(2 * dim, dim)
        nn.init.xavier_uniform_(self.concat.weight)
        nn.init.zeros_(self.concat.bias)

    def forward(self, v: torch.Tensor, t: torch.Tensor) -> List[torch.Tensor]:
        sum_ = v + t
        max_ = torch.max(v, t)
        concat = self.concat(torch.cat([v, t], dim=1))
        v_only = v
        t_only = t
        return [sum_, max_, concat, v_only, t_only]


class Gate(nn.Module):
    def __init__(self, dim: int, n_ops: int):
        super().__init__()
        self.logits = nn.Linear(dim, n_ops)
        nn.init.xavier_uniform_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)

    def forward(self, ctx: torch.Tensor, tau: float, hard: bool) -> torch.Tensor:
        return torch.nn.functional.gumbel_softmax(self.logits(ctx), tau=tau, hard=hard, dim=-1)


class DynMMFusion2(nn.Module):
    """
    Two-modality DynMM:
      1) Per-mod encoders to D.
      2) Gate over ops {sum, max, concat, v_only, t_only}.
      3) Weighted mixture of op outputs.
    """

    def __init__(
        self,
        in_dims: Dict[str, int],
        D: int,
        *,
        arch: str,
        n_layers: int,
        hidden: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.enc = nn.ModuleDict(
            {
                "image_latents": make_encoder(in_dims["image_latents"], D, n_layers, hidden, dropout, arch),
                "caption_embeddings": make_encoder(in_dims["caption_embeddings"], D, n_layers, hidden, dropout, arch),
            }
        )
        self.ops = DynMMOps2(D)
        self.gate = Gate(D, n_ops=len(self.ops.OPS))

    def encode(self, x: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        v = self.enc["image_latents"](x["image_latents"])
        t = self.enc["caption_embeddings"](x["caption_embeddings"])
        return v, t

    def forward(self, x: Dict[str, torch.Tensor], tau: float, hard: bool = False) -> torch.Tensor:
        v, t = self.encode(x)
        ctx = (v + t) / 2.0
        probs = self.gate(ctx, tau=tau, hard=hard)
        ops_out = self.ops(v, t)
        stacked = torch.stack(ops_out, dim=1)
        fused = torch.sum(probs.unsqueeze(-1) * stacked, dim=1)
        return fused


class ParamPad(nn.Module):
    """Adds unused trainable params to match a target parameter count."""

    def __init__(self, n_params: int) -> None:
        super().__init__()
        self.pad = nn.Parameter(torch.zeros(int(n_params)))


def _tau(ep: int, tau0: float, tau_min: float, tau_decay: float) -> float:
    return max(tau_min, tau0 * (tau_decay ** (ep - 1)))


def _sample_uniform_op_idx(batch_size: int, n_ops: int, device: torch.device) -> torch.Tensor:
    return torch.randint(low=0, high=n_ops, size=(batch_size,), device=device, dtype=torch.long)


def _make_loader(
    img: np.ndarray, txt: np.ndarray, labels: np.ndarray, batch_size: int, shuffle: bool
) -> DataLoader:
    ds = TensorDataset(
        torch.from_numpy(img).to(torch.float32),
        torch.from_numpy(txt).to(torch.float32),
        torch.from_numpy(labels).to(torch.float32),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def _num_corruptions_for_rows(rows: List[dict], side: str) -> List[int | None]:
    cache: Dict[str, dict] = {}
    out: List[int | None] = []
    for r in rows:
        meta_path = r.get("meta_path")
        if not meta_path:
            out.append(None)
            continue
        meta = cache.get(meta_path)
        if meta is None:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            cache[meta_path] = meta
        out.append(meta.get("corruptions", {}).get(side, {}).get("num_corruptions"))
    return out


def _group_indices_by_num_corruptions(rows: List[dict], side: str) -> Dict[int, List[int]]:
    groups: Dict[int, List[int]] = {}
    num_corrs = _num_corruptions_for_rows(rows, side)
    for i, n in enumerate(num_corrs):
        if n is None:
            continue
        groups.setdefault(int(n), []).append(i)
    return groups


def _filter_num_corruptions(
    img: np.ndarray, txt: np.ndarray, rows: List[dict], side: str, target: int
) -> tuple[np.ndarray, np.ndarray, List[dict]]:
    keep_idx = []
    nums = _num_corruptions_for_rows(rows, side)
    for i, n in enumerate(nums):
        if n is not None and int(n) == target:
            keep_idx.append(i)
    if not keep_idx:
        raise ValueError(f"No samples with num_corruptions={target} for side={side}")
    keep_idx = np.asarray(keep_idx, dtype=np.int64)
    img_f = img[keep_idx]
    txt_f = txt[keep_idx]
    rows_f = [rows[i] for i in keep_idx.tolist()]
    return img_f, txt_f, rows_f


def _train_stage1(
    dynmm: DynMMFusion2,
    probe: nn.Module,
    loader: DataLoader,
    *,
    label_idxs: List[int],
    epochs: int,
    lr: float,
    weight_decay: float,
    step_size: int,
    device: torch.device,
) -> None:
    params = list(dynmm.parameters()) + list(probe.parameters())
    optim = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optim, step_size=step_size, gamma=0.2)
    loss_fn = nn.BCEWithLogitsLoss()

    n_ops = len(dynmm.ops.OPS)
    for ep in range(1, epochs + 1):
        dynmm.train()
        probe.train()
        pbar = tqdm(loader, desc=f"[DynMM S1 ep {ep:02d}]")
        for img, txt, labels in pbar:
            img = img.to(device)
            txt = txt.to(device)
            labels = labels.to(device)[:, label_idxs]

            v, t = dynmm.encode({"image_latents": img, "caption_embeddings": txt})
            ops_out = dynmm.ops(v, t)
            stacked = torch.stack(ops_out, dim=1)
            op_idx = _sample_uniform_op_idx(stacked.shape[0], n_ops, device)
            sel = torch.nn.functional.one_hot(op_idx, num_classes=n_ops).float()
            fused = torch.sum(sel.unsqueeze(-1) * stacked, dim=1)

            logits = probe(fused)
            loss = loss_fn(logits, labels)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        scheduler.step()


def _train_stage2(
    dynmm: DynMMFusion2,
    probe: nn.Module,
    loader: DataLoader,
    *,
    label_idxs: List[int],
    epochs: int,
    lr: float,
    weight_decay: float,
    step_size: int,
    tau0: float,
    tau_min: float,
    tau_decay: float,
    device: torch.device,
) -> None:
    params = list(dynmm.parameters()) + list(probe.parameters())
    optim = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optim, step_size=step_size, gamma=0.2)
    loss_fn = nn.BCEWithLogitsLoss()

    for ep in range(1, epochs + 1):
        dynmm.train()
        probe.train()
        tau = _tau(ep, tau0, tau_min, tau_decay)
        pbar = tqdm(loader, desc=f"[DynMM S2 ep {ep:02d} tau={tau:.2f}]")
        for img, txt, labels in pbar:
            img = img.to(device)
            txt = txt.to(device)
            labels = labels.to(device)[:, label_idxs]

            fused = dynmm({"image_latents": img, "caption_embeddings": txt}, tau=tau, hard=False)
            logits = probe(fused)
            loss = loss_fn(logits, labels)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        scheduler.step()


def _fuse_dynmm(
    dynmm: DynMMFusion2,
    img: np.ndarray,
    txt: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
    tau: float,
    hard: bool,
) -> torch.Tensor:
    dynmm.eval()
    out: List[torch.Tensor] = []
    with torch.inference_mode():
        pbar = tqdm(range(0, len(img), batch_size), desc="[DynMM fuse]")
        for i in pbar:
            img_b = torch.from_numpy(img[i : i + batch_size]).to(device)
            txt_b = torch.from_numpy(txt[i : i + batch_size]).to(device)
            fused = dynmm({"image_latents": img_b, "caption_embeddings": txt_b}, tau=tau, hard=hard)
            out.append(fused.cpu())
    return torch.cat(out, dim=0)


def _train_probe(
    fused: torch.Tensor,
    labels: torch.Tensor,
    label_idxs: List[int],
    *,
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    device: torch.device,
) -> nn.Module:
    probe = nn.Linear(fused.shape[1], len(label_idxs)).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    probe.train()
    for _ in range(epochs):
        pbar = tqdm(range(0, fused.shape[0], batch_size), desc="[Probe train]")
        for i in pbar:
            xb = fused[i : i + batch_size].to(device)
            yb = labels[i : i + batch_size][:, label_idxs].to(device)
            opt.zero_grad(set_to_none=True)
            logits = probe(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
    probe.eval()
    return probe


def _eval_f1(
    probe: nn.Module,
    fused: torch.Tensor,
    labels: torch.Tensor,
    label_idxs: List[int],
    *,
    batch_size: int,
    device: torch.device,
) -> float:
    num_labels = len(label_idxs)
    f1 = F1Score(task="multilabel", num_labels=num_labels, average="macro").to(device)
    with torch.inference_mode():
        pbar = tqdm(range(0, fused.shape[0], batch_size), desc="[Probe eval]")
        for i in pbar:
            xb = fused[i : i + batch_size].to(device)
            yb = labels[i : i + batch_size][:, label_idxs].to(device)
            logits = probe(xb)
            preds = (torch.sigmoid(logits) > 0.5).to(torch.int64)
            f1.update(preds, yb.to(torch.int64))
    return float(f1.compute().cpu().item())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_DYNMM_BATCH_SIZE)
    parser.add_argument("--stage1-epochs", type=int, default=DEFAULT_DYNMM_STAGE1_EPOCHS)
    parser.add_argument("--stage2-epochs", type=int, default=DEFAULT_DYNMM_STAGE2_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_DYNMM_LR)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_DYNMM_WEIGHT_DECAY)
    parser.add_argument("--step-size", type=int, default=DEFAULT_DYNMM_STEP_SIZE)
    parser.add_argument("--tau0", type=float, default=DEFAULT_DYNMM_TAU0)
    parser.add_argument("--tau-min", type=float, default=DEFAULT_DYNMM_TAU_MIN)
    parser.add_argument("--tau-decay", type=float, default=DEFAULT_DYNMM_TAU_DECAY)
    parser.add_argument("--arch", type=str, default="mlp", choices=["mlp", "resmlp"])
    parser.add_argument("--workspace-dim", type=int, default=256)
    parser.add_argument("--n-layers", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--eval-tau", type=float, default=DEFAULT_DYNMM_EVAL_TAU)
    parser.add_argument(
        "--gw-ckpt",
        type=Path,
        default=DEFAULT_GW_CKPT,
        help="Only used to copy arch/ws dims; weights NOT loaded.",
    )
    parser.add_argument("--match-gw-params", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--n-tasks", type=int, default=4)
    parser.add_argument("--train-tasks", type=str, default="")
    parser.add_argument("--probe-epochs", type=int, default=10)
    parser.add_argument("--probe-lr", type=float, default=1e-3)
    parser.add_argument("--probe-weight-decay", type=float, default=0.0)
    parser.add_argument("--run-name", type=str, default="l3o_dynmm")
    parser.add_argument("--seed", type=int, default=DEFAULT_DYNMM_SEED)
    parser.add_argument("--emb-dir", type=Path, default=None, help="Override embeddings directory")
    args = parser.parse_args()

    _set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    emb_dir = _require_emb_dir(args.emb_dir)
    print(f"[embeddings] {emb_dir}")

    # Label map from clean (for consistent splits)
    img_tr_c, txt_tr_c, rows_tr_c = load_embeddings(emb_dir, "train", {"clean"})
    label_map = build_label_map(rows_tr_c)
    label_splits = _split_label_indices(label_map, args.n_tasks)
    train_tasks = _parse_tasks(args.train_tasks, args.n_tasks)

    (args.output_dir / "label_map_clean.json").write_text(json.dumps(label_map, indent=2), encoding="utf-8")
    (args.output_dir / "label_splits.json").write_text(
        json.dumps({"n_tasks": args.n_tasks, "splits": label_splits}, indent=2), encoding="utf-8"
    )

    # Corrupted train/val/test
    img_tr_i, txt_tr_i, rows_tr_i = load_embeddings(emb_dir, "train", {"image"})
    img_tr_t, txt_tr_t, rows_tr_t = load_embeddings(emb_dir, "train", {"text"})
    img_tr_i, txt_tr_i, rows_tr_i = _filter_num_corruptions(img_tr_i, txt_tr_i, rows_tr_i, "image", target=4)
    img_tr_t, txt_tr_t, rows_tr_t = _filter_num_corruptions(img_tr_t, txt_tr_t, rows_tr_t, "text", target=4)
    img_tr = np.concatenate([img_tr_i, img_tr_t], axis=0)
    txt_tr = np.concatenate([txt_tr_i, txt_tr_t], axis=0)
    rows_tr = rows_tr_i + rows_tr_t
    labels_tr_full = torch.from_numpy(make_label_matrix(rows_tr, label_map))

    img_te_i, txt_te_i, rows_te_i = load_embeddings(emb_dir, "test", {"image"})
    img_te_t, txt_te_t, rows_te_t = load_embeddings(emb_dir, "test", {"text"})
    img_te_i, txt_te_i, rows_te_i = _filter_num_corruptions(img_te_i, txt_te_i, rows_te_i, "image", target=4)
    img_te_t, txt_te_t, rows_te_t = _filter_num_corruptions(img_te_t, txt_te_t, rows_te_t, "text", target=4)
    labels_te_i = torch.from_numpy(make_label_matrix(rows_te_i, label_map))
    labels_te_t = torch.from_numpy(make_label_matrix(rows_te_t, label_map))

    # DynMM dims (optionally from GW ckpt for parity only)
    in_dims = {"image_latents": int(img_tr.shape[1]), "caption_embeddings": int(txt_tr.shape[1])}
    if args.gw_ckpt is not None:
        ckpt = torch.load(args.gw_ckpt, map_location="cpu", weights_only=False)
        cfg = parse_config_from_name(args.gw_ckpt.parent.name)
        if cfg is None:
            cfg = infer_config_from_state_dict(ckpt["state_dict"])
        args.arch = cfg["arch"]
        args.workspace_dim = int(cfg["ws"])
        args.n_layers = int(cfg["n_layers"])
        args.hidden_dim = int(cfg["hidden"])

    results: Dict[str, Dict[str, Dict[str, float]]] = {"image": {}, "text": {}}
    per_num: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {"image": {}, "text": {}}
    groups_img = {4: list(range(len(rows_te_i)))}  # only num_corruptions=4
    groups_txt = {4: list(range(len(rows_te_t)))}  # only num_corruptions=4

    for task_idx in train_tasks:
        label_idxs_train = label_splits[task_idx]

        dynmm = DynMMFusion2(
            in_dims,
            args.workspace_dim,
            arch=args.arch,
            n_layers=args.n_layers,
            hidden=args.hidden_dim,
            dropout=args.dropout,
        ).to(device)
        probe_train = nn.Linear(args.workspace_dim, len(label_idxs_train)).to(device)

        # Optional param pad for parity
        if args.gw_ckpt is not None and args.match_gw_params:
            gw_model = build_model(args.gw_ckpt, in_dims["image_latents"], in_dims["caption_embeddings"])
            gw_params = count_params(gw_model)
            dyn_params = count_params(dynmm) + count_params(probe_train)
            if dyn_params < gw_params:
                dynmm.param_pad = ParamPad(gw_params - dyn_params).to(device)

        train_loader = _make_loader(img_tr, txt_tr, labels_tr_full.numpy(), args.batch_size, shuffle=True)

        if args.stage1_epochs > 0:
            _train_stage1(
                dynmm,
                probe_train,
                train_loader,
                label_idxs=label_idxs_train,
                epochs=args.stage1_epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                step_size=args.step_size,
                device=device,
            )
        if args.stage2_epochs > 0:
            _train_stage2(
                dynmm,
                probe_train,
                train_loader,
                label_idxs=label_idxs_train,
                epochs=args.stage2_epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                step_size=args.step_size,
                tau0=args.tau0,
                tau_min=args.tau_min,
                tau_decay=args.tau_decay,
                device=device,
            )

        # Freeze dynmm; train probe per eval task (corrupted train fused)
        dynmm.eval()
        fused_tr = _fuse_dynmm(
            dynmm, img_tr, txt_tr, batch_size=args.batch_size, device=device, tau=args.eval_tau, hard=True
        )

        train_key = f"train_task_{task_idx}"
        results["image"][train_key] = {}
        results["text"][train_key] = {}
        per_num["image"][train_key] = {}
        per_num["text"][train_key] = {}

        for eval_idx, eval_label_idxs in enumerate(label_splits):
            eval_key = f"eval_task_{eval_idx}"
            # Train probe on fused train (corrupted) for this eval task
            probe_eval = _train_probe(
                fused_tr,
                labels_tr_full,
                eval_label_idxs,
                epochs=args.probe_epochs,
                lr=args.probe_lr,
                weight_decay=args.probe_weight_decay,
                batch_size=args.batch_size,
                device=device,
            )

            # Fused test (image/text) with dynmm (hard gate, tau=eval_tau)
            fused_te_img = _fuse_dynmm(
                dynmm, img_te_i, txt_te_i, batch_size=args.batch_size, device=device, tau=args.eval_tau, hard=True
            )
            fused_te_txt = _fuse_dynmm(
                dynmm, img_te_t, txt_te_t, batch_size=args.batch_size, device=device, tau=args.eval_tau, hard=True
            )

            score_img = _eval_f1(
                probe_eval, fused_te_img, labels_te_i, eval_label_idxs, batch_size=args.batch_size, device=device
            )
            score_txt = _eval_f1(
                probe_eval, fused_te_txt, labels_te_t, eval_label_idxs, batch_size=args.batch_size, device=device
            )
            results["image"][train_key][eval_key] = score_img
            results["text"][train_key][eval_key] = score_txt

            per_num["image"][train_key][eval_key] = {}
            per_num["text"][train_key][eval_key] = {}

            for count, idxs in sorted(groups_img.items()):
                idxs_arr = torch.as_tensor(idxs, dtype=torch.long)
                s = _eval_f1(
                    probe_eval,
                    fused_te_img[idxs_arr],
                    labels_te_i[idxs_arr],
                    eval_label_idxs,
                    batch_size=args.batch_size,
                    device=device,
                )
                per_num["image"][train_key][eval_key][str(count)] = s

            for count, idxs in sorted(groups_txt.items()):
                idxs_arr = torch.as_tensor(idxs, dtype=torch.long)
                s = _eval_f1(
                    probe_eval,
                    fused_te_txt[idxs_arr],
                    labels_te_t[idxs_arr],
                    eval_label_idxs,
                    batch_size=args.batch_size,
                    device=device,
                )
                per_num["text"][train_key][eval_key][str(count)] = s

        torch.save(dynmm.state_dict(), args.output_dir / f"dynmm_state_task{task_idx}.pt")

    (args.output_dir / "l3o_dynmm_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (args.output_dir / "l3o_dynmm_results_by_num.json").write_text(
        json.dumps(per_num, indent=2), encoding="utf-8"
    )

    # Plot combined heatmaps (image/text)
    combos = [(t, e) for t in train_tasks for e in range(args.n_tasks)]
    row_labels = [f"train{t}->eval{e}" for t, e in combos]

    plot_data = [
        ("image", rows_te_i, "image"),
        ("text", rows_te_t, "text"),
    ]
    mats = []
    counts_list = []
    for side, rows, num_key in plot_data:
        counts = sorted(_group_indices_by_num_corruptions(rows, num_key).keys())
        mat = np.zeros((len(combos), len(counts)), dtype=np.float32)
        for r, (t_idx, e_idx) in enumerate(combos):
            train_key = f"train_task_{t_idx}"
            eval_key = f"eval_task_{e_idx}"
            for c, count in enumerate(counts):
                mat[r, c] = per_num[side][train_key][eval_key][str(count)]
        mats.append(mat)
        counts_list.append(counts)

    fig, axes = plt.subplots(2, 1, figsize=(max(10, 0.6 * max(len(c) for c in counts_list)), 12), sharey=True)
    for ax, (side, _, _), mat, counts in zip(axes, plot_data, mats, counts_list):
        im = ax.imshow(mat, aspect="auto", vmin=0.0, vmax=1.0, cmap="viridis")
        ax.set_xticks(np.arange(len(counts)), [str(c) for c in counts], rotation=0)
        ax.set_yticks(np.arange(len(row_labels)), row_labels)
        ax.set_title(f"{side} corruption (test, by num_corruptions)")
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02, label="F1 mean")
    fig.tight_layout()
    plot_path = Path("plots") / f"{args.run_name}_task_matrix.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)

    print(f"Wrote {args.output_dir / 'l3o_dynmm_results.json'}")
    print(f"Wrote {args.output_dir / 'l3o_dynmm_results_by_num.json'}")
    print(f"Wrote {plot_path}")


if __name__ == "__main__":
    main()
