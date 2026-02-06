#!/usr/bin/env python3
"""
L3O GMU: train GMU end-to-end on corrupted data for one label task, then
freeze GMU and retrain a fresh probe per eval task. Outputs per train-task x
eval-task F1 across num_corruptions buckets in one plot.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchmetrics.classification import F1Score
from tqdm import tqdm

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PREFERRED_EMB_DIR = Path("./embeddings/corrupted_embeddings")

from probe_defaults import (
    DEFAULT_GW_CKPT,
    DEFAULT_PROBE_ACTIVATION,
    DEFAULT_PROBE_BATCH_SIZE,
    DEFAULT_PROBE_DROPOUT,
    DEFAULT_PROBE_EPOCHS,
    DEFAULT_PROBE_HIDDEN_DIMS,
    DEFAULT_PROBE_LR,
    DEFAULT_PROBE_WEIGHT_DECAY,
    parse_hidden_dims,
)
from training_defaults import (
    DEFAULT_GMU_BATCH_SIZE,
    DEFAULT_GMU_DROPOUT,
    DEFAULT_GMU_EPOCHS,
    DEFAULT_GMU_HIDDEN_DIM,
    DEFAULT_GMU_LR,
    DEFAULT_GMU_N_LAYERS,
    DEFAULT_GMU_SCHEDULER,
    DEFAULT_GMU_SEED,
    DEFAULT_GMU_STEP_SIZE,
    DEFAULT_GMU_WEIGHT_DECAY,
    DEFAULT_GMU_WORKSPACE_DIM,
)
from probe_gw_latents import (
    build_label_map,
    build_model,
    infer_config_from_state_dict,
    load_embeddings,
    make_label_matrix,
    parse_config_from_name,
)
from probe_mlp import build_mlp_probe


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


class GMUFusion2(nn.Module):
    """
    Two-modality GMU:
      1) Per-mod encoders to D.
      2) Gate over mods with independent sigmoids.
      3) Weighted sum of tanh-projected mods.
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
        self.W_v = nn.Linear(D, D, bias=True)
        self.W_t = nn.Linear(D, D, bias=True)
        self.gate_gen = nn.Linear(2 * D, D, bias=True)
        self.sigmoid = nn.Sigmoid()

    def encode(self, x: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        v = self.enc["image_latents"](x["image_latents"])
        t = self.enc["caption_embeddings"](x["caption_embeddings"])
        return v, t

    def forward(self, x: Dict[str, torch.Tensor]) -> torch.Tensor:
        v, t = self.encode(x)
        concat = torch.cat([v, t], dim=1)
        z = self.sigmoid(self.gate_gen(concat))
        y_v = torch.tanh(self.W_v(v))
        y_t = torch.tanh(self.W_t(t))
        return z * y_v + (1 - z) * y_t


def _make_loader(
    img: np.ndarray, txt: np.ndarray, labels: np.ndarray, batch_size: int, shuffle: bool
) -> DataLoader:
    ds = TensorDataset(
        torch.from_numpy(img).to(torch.float32),
        torch.from_numpy(txt).to(torch.float32),
        torch.from_numpy(labels).to(torch.float32),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def _train_epoch(
    model: GMUFusion2,
    probe: nn.Module,
    loader: DataLoader,
    *,
    label_idxs: List[int],
    device: torch.device,
    loss_fn: nn.Module,
    optim: torch.optim.Optimizer,
    epoch: int,
    total_epochs: int,
) -> None:
    model.train()
    probe.train()
    pbar = tqdm(loader, desc=f"[GMU ep {epoch:02d}/{total_epochs:02d}]")
    for img, txt, labels in pbar:
        img = img.to(device)
        txt = txt.to(device)
        labels = labels.to(device)[:, label_idxs]
        fused = model({"image_latents": img, "caption_embeddings": txt})
        logits = probe(fused)
        loss = loss_fn(logits, labels)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()


def _fuse_gmu(
    model: GMUFusion2,
    img: np.ndarray,
    txt: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
    desc: str,
) -> torch.Tensor:
    model.eval()
    out: List[torch.Tensor] = []
    with torch.inference_mode():
        pbar = tqdm(range(0, len(img), batch_size), desc=desc)
        for i in pbar:
            img_b = torch.from_numpy(img[i : i + batch_size]).to(device)
            txt_b = torch.from_numpy(txt[i : i + batch_size]).to(device)
            fused = model({"image_latents": img_b, "caption_embeddings": txt_b})
            out.append(fused.cpu())
    return torch.cat(out, dim=0)


def _train_probe(
    fused: torch.Tensor,
    labels: torch.Tensor,
    label_idxs: List[int],
    *,
    hidden_dims: List[int],
    dropout: float,
    activation: str,
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    device: torch.device,
) -> nn.Module:
    probe = build_mlp_probe(
        input_dim=fused.shape[1],
        num_labels=len(label_idxs),
        hidden_dims=hidden_dims,
        dropout=dropout,
        activation=activation,
    ).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    probe.train()
    dataset = TensorDataset(fused, labels[:, label_idxs])
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    for ep in range(1, epochs + 1):
        pbar = tqdm(loader, desc=f"[Probe ep {ep:02d}/{epochs:02d}]")
        for xb, yb in pbar:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = probe(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
    probe.eval()
    return probe


def _eval_f1_fused(
    probe: nn.Module,
    fused: torch.Tensor,
    labels: torch.Tensor,
    label_idxs: List[int],
    *,
    batch_size: int,
    device: torch.device,
    show_progress: bool = True,
) -> float:
    f1 = F1Score(task="multilabel", num_labels=len(label_idxs), average="macro").to(device)
    with torch.inference_mode():
        iterator = range(0, fused.shape[0], batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="[Probe eval]")
        for i in iterator:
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
    parser.add_argument("--batch-size", type=int, default=DEFAULT_GMU_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_GMU_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_GMU_LR)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_GMU_WEIGHT_DECAY)
    parser.add_argument(
        "--scheduler",
        type=str,
        default=DEFAULT_GMU_SCHEDULER,
        choices=["step", "cosine", "none"],
    )
    parser.add_argument("--step-size", type=int, default=DEFAULT_GMU_STEP_SIZE)
    parser.add_argument("--gamma", type=float, default=0.2)
    parser.add_argument("--dropout", type=float, default=DEFAULT_GMU_DROPOUT)
    parser.add_argument(
        "--probe-hidden-dims",
        type=str,
        default=",".join(str(x) for x in DEFAULT_PROBE_HIDDEN_DIMS),
    )
    parser.add_argument("--probe-dropout", type=float, default=DEFAULT_PROBE_DROPOUT)
    parser.add_argument("--probe-activation", type=str, default=DEFAULT_PROBE_ACTIVATION)
    parser.add_argument("--probe-epochs", type=int, default=DEFAULT_PROBE_EPOCHS)
    parser.add_argument("--probe-lr", type=float, default=DEFAULT_PROBE_LR)
    parser.add_argument("--probe-weight-decay", type=float, default=DEFAULT_PROBE_WEIGHT_DECAY)
    parser.add_argument("--probe-batch-size", type=int, default=DEFAULT_PROBE_BATCH_SIZE)
    parser.add_argument("--arch", type=str, default="resmlp", choices=["mlp", "resmlp"])
    parser.add_argument("--workspace-dim", type=int, default=DEFAULT_GMU_WORKSPACE_DIM)
    parser.add_argument("--n-layers", type=int, default=DEFAULT_GMU_N_LAYERS)
    parser.add_argument("--hidden-dim", type=int, default=DEFAULT_GMU_HIDDEN_DIM)
    parser.add_argument(
        "--gw-ckpt",
        type=Path,
        default=DEFAULT_GW_CKPT,
        help="Only used to copy arch/ws dims; weights NOT used for training.",
    )
    parser.add_argument("--match-gw-params", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--n-tasks", type=int, default=4)
    parser.add_argument("--train-tasks", type=str, default="")
    parser.add_argument("--run-name", type=str, default="l3o_gmu")
    parser.add_argument("--seed", type=int, default=DEFAULT_GMU_SEED)
    parser.add_argument("--emb-dir", type=Path, default=None, help="Override embeddings directory")
    args = parser.parse_args()

    _set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    emb_dir = _require_emb_dir(args.emb_dir)
    print(f"[embeddings] {emb_dir}")

    img_tr_c, txt_tr_c, rows_tr_c = load_embeddings(emb_dir, "train", {"clean"})
    label_map = build_label_map(rows_tr_c)
    label_splits = _split_label_indices(label_map, args.n_tasks)
    train_tasks = _parse_tasks(args.train_tasks, args.n_tasks)

    (args.output_dir / "label_map_clean.json").write_text(json.dumps(label_map, indent=2), encoding="utf-8")
    (args.output_dir / "label_splits.json").write_text(
        json.dumps({"n_tasks": args.n_tasks, "splits": label_splits}, indent=2), encoding="utf-8"
    )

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

    gw_params = None
    if args.gw_ckpt is not None and args.match_gw_params:
        # Parity pad removed by request; still load GW for logging/arch parity.
        gw_model = build_model(args.gw_ckpt, in_dims["image_latents"], in_dims["caption_embeddings"])
        gw_params = count_params(gw_model)

    hidden_dims = parse_hidden_dims(args.probe_hidden_dims)
    results: Dict[str, Dict[str, Dict[str, float]]] = {"image": {}, "text": {}}
    per_num: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {"image": {}, "text": {}}

    for task_idx in train_tasks:
        label_idxs_train = label_splits[task_idx]

        gmu = GMUFusion2(
            in_dims,
            args.workspace_dim,
            arch=args.arch,
            n_layers=args.n_layers,
            hidden=args.hidden_dim,
            dropout=args.dropout,
        ).to(device)
        probe_train = build_mlp_probe(
            input_dim=args.workspace_dim,
            num_labels=len(label_idxs_train),
            hidden_dims=hidden_dims,
            dropout=args.probe_dropout,
            activation=args.probe_activation,
        ).to(device)

        # Parity padding disabled; we only compute params for reporting.

        train_loader = _make_loader(img_tr, txt_tr, labels_tr_full.numpy(), args.batch_size, shuffle=True)
        params = list(gmu.parameters()) + list(probe_train.parameters())
        optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
        if args.scheduler == "cosine":
            lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=max(1, args.epochs))
        elif args.scheduler == "step":
            lr_scheduler = torch.optim.lr_scheduler.StepLR(optim, step_size=args.step_size, gamma=args.gamma)
        else:
            lr_scheduler = None
        loss_fn = nn.BCEWithLogitsLoss()

        for ep in range(1, args.epochs + 1):
            _train_epoch(
                gmu,
                probe_train,
                train_loader,
                label_idxs=label_idxs_train,
                device=device,
                loss_fn=loss_fn,
                optim=optim,
                epoch=ep,
                total_epochs=args.epochs,
            )
            if lr_scheduler is not None:
                lr_scheduler.step()

        gmu.eval()
        fused_tr = _fuse_gmu(
            gmu, img_tr, txt_tr, batch_size=args.batch_size, device=device, desc="[GMU fuse train]"
        )
        fused_te_img = _fuse_gmu(
            gmu, img_te_i, txt_te_i, batch_size=args.batch_size, device=device, desc="[GMU fuse test:image]"
        )
        fused_te_txt = _fuse_gmu(
            gmu, img_te_t, txt_te_t, batch_size=args.batch_size, device=device, desc="[GMU fuse test:text]"
        )

        train_key = f"train_task_{task_idx}"
        results["image"][train_key] = {}
        results["text"][train_key] = {}
        per_num["image"][train_key] = {}
        per_num["text"][train_key] = {}

        groups_img = {4: list(range(len(rows_te_i)))}  # only num_corruptions=4
        groups_txt = {4: list(range(len(rows_te_t)))}  # only num_corruptions=4

        for eval_idx, eval_label_idxs in enumerate(label_splits):
            eval_key = f"eval_task_{eval_idx}"
            probe_eval = _train_probe(
                fused_tr,
                labels_tr_full,
                eval_label_idxs,
                hidden_dims=hidden_dims,
                dropout=args.probe_dropout,
                activation=args.probe_activation,
                epochs=args.probe_epochs,
                lr=args.probe_lr,
                weight_decay=args.probe_weight_decay,
                batch_size=args.probe_batch_size,
                device=device,
            )

            score_img = _eval_f1_fused(
                probe_eval,
                fused_te_img,
                labels_te_i,
                eval_label_idxs,
                batch_size=args.probe_batch_size,
                device=device,
            )
            score_txt = _eval_f1_fused(
                probe_eval,
                fused_te_txt,
                labels_te_t,
                eval_label_idxs,
                batch_size=args.probe_batch_size,
                device=device,
            )
            results["image"][train_key][eval_key] = score_img
            results["text"][train_key][eval_key] = score_txt

            per_num["image"][train_key][eval_key] = {}
            per_num["text"][train_key][eval_key] = {}

            for count, idxs in sorted(groups_img.items()):
                idxs_arr = torch.as_tensor(idxs, dtype=torch.long)
                s = _eval_f1_fused(
                    probe_eval,
                    fused_te_img[idxs_arr],
                    labels_te_i[idxs_arr],
                    eval_label_idxs,
                    batch_size=args.probe_batch_size,
                    device=device,
                    show_progress=False,
                )
                per_num["image"][train_key][eval_key][str(count)] = s

            for count, idxs in sorted(groups_txt.items()):
                idxs_arr = torch.as_tensor(idxs, dtype=torch.long)
                s = _eval_f1_fused(
                    probe_eval,
                    fused_te_txt[idxs_arr],
                    labels_te_t[idxs_arr],
                    eval_label_idxs,
                    batch_size=args.probe_batch_size,
                    device=device,
                    show_progress=False,
                )
                per_num["text"][train_key][eval_key][str(count)] = s

        torch.save(gmu.state_dict(), args.output_dir / f"gmu_state_task{task_idx}.pt")

    (args.output_dir / "l3o_gmu_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (args.output_dir / "l3o_gmu_results_by_num.json").write_text(
        json.dumps(per_num, indent=2), encoding="utf-8"
    )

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

    print(f"Wrote {args.output_dir / 'l3o_gmu_results.json'}")
    print(f"Wrote {args.output_dir / 'l3o_gmu_results_by_num.json'}")
    print(f"Wrote {plot_path}")


if __name__ == "__main__":
    main()
