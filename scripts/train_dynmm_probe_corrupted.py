#!/usr/bin/env python3
"""
Train DynMM end-to-end on corrupted MM-IMDb embeddings for the same probe objective.
Defaults are centralized in training_defaults.py as the canonical DynMM recipe.

Process mirrors dynmm_train.py:
  Stage 1: uniform op sampling (no gate).
  Stage 2: Gumbel-Softmax gated ops with tau annealing (hard at eval).

Outputs mirror train_attention_probe_corrupted.py (JSON + per-method JSON + plot).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchmetrics.classification import F1Score
import matplotlib.pyplot as plt

from probe_defaults import (
    DEFAULT_GW_CKPT,
    DEFAULT_PROBE_ACTIVATION,
    DEFAULT_PROBE_DROPOUT,
    DEFAULT_PROBE_HIDDEN_DIMS,
)
from training_defaults import (
    DEFAULT_DYNMM_BATCH_SIZE,
    DEFAULT_DYNMM_DROPOUT,
    DEFAULT_DYNMM_EVAL_TAU,
    DEFAULT_DYNMM_LR,
    DEFAULT_DYNMM_RUN_NAME,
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
    chance_f1_mean,
    group_indices_by_method,
    infer_config_from_state_dict,
    load_embeddings,
    make_label_matrix,
    parse_config_from_name,
    build_model,
)
from probe_mlp import build_mlp_probe


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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


def _train_stage1(
    dynmm: DynMMFusion2,
    probe: nn.Module,
    loader: DataLoader,
    *,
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
        for img, txt, labels in loader:
            img = img.to(device)
            txt = txt.to(device)
            labels = labels.to(device)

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
        for img, txt, labels in loader:
            img = img.to(device)
            txt = txt.to(device)
            labels = labels.to(device)

            fused = dynmm({"image_latents": img, "caption_embeddings": txt}, tau=tau, hard=False)
            logits = probe(fused)
            loss = loss_fn(logits, labels)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        scheduler.step()


def _eval_f1(
    dynmm: DynMMFusion2,
    probe: nn.Module,
    img: np.ndarray,
    txt: np.ndarray,
    labels: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
    tau: float,
    hard: bool,
    fixedshared: bool = False,
    oracle_domain: str | None = None,
) -> float:
    f1 = F1Score(task="multilabel", num_labels=labels.shape[1], average="macro").to(device)
    loader = _make_loader(img, txt, labels, batch_size=batch_size, shuffle=False)
    dynmm.eval()
    probe.eval()
    with torch.inference_mode():
        for img_b, txt_b, yb in loader:
            img_b = img_b.to(device)
            txt_b = txt_b.to(device)
            yb = yb.to(device)
            if oracle_domain is not None:
                v, t = dynmm.encode({"image_latents": img_b, "caption_embeddings": txt_b})
                fused = v if oracle_domain == "image" else t
            elif fixedshared:
                v, t = dynmm.encode({"image_latents": img_b, "caption_embeddings": txt_b})
                fused = (v + t) / 2.0
            else:
                fused = dynmm({"image_latents": img_b, "caption_embeddings": txt_b}, tau=tau, hard=hard)
            logits = probe(fused)
            preds = (torch.sigmoid(logits) > 0.5).to(torch.int64)
            f1.update(preds, yb.to(torch.int64))
    return float(f1.compute().cpu().item())


def _has_embeddings(emb_dir: Path) -> bool:
    needed = [
        emb_dir / "image_embeddings_train.npy",
        emb_dir / "text_embeddings_train.npy",
        emb_dir / "index_train.jsonl",
        emb_dir / "image_embeddings_val.npy",
        emb_dir / "text_embeddings_val.npy",
        emb_dir / "index_val.jsonl",
        emb_dir / "image_embeddings_test.npy",
        emb_dir / "text_embeddings_test.npy",
        emb_dir / "index_test.jsonl",
    ]
    return all(p.exists() for p in needed)


def _infer_emb_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        explicit = explicit.expanduser().resolve()
        if _has_embeddings(explicit):
            return explicit

    preferred = Path("./embeddings/corrupted_embeddings")
    if _has_embeddings(preferred):
        return preferred

    env_dir = os.getenv("MMIMDB_CORRUPTED_EMB_DIR")
    if env_dir:
        env_path = Path(env_dir).expanduser().resolve()
        if _has_embeddings(env_path):
            return env_path

    candidates = []
    for cand in Path.cwd().glob("corrupted_embeddings*"):
        if cand.is_dir() and _has_embeddings(cand):
            candidates.append(cand)
    if candidates:
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[0]

    try:
        from dataset import CORRUPTED_EMB_DIR
        if _has_embeddings(CORRUPTED_EMB_DIR):
            return CORRUPTED_EMB_DIR
    except Exception:
        pass

    if explicit is not None:
        raise FileNotFoundError(f"Embeddings not found in {explicit}")
    raise FileNotFoundError(
        "Could not locate corrupted embeddings. Pass --emb-dir or set MMIMDB_CORRUPTED_EMB_DIR."
    )


def _require_gw_cfg() -> dict:
    cfg = parse_config_from_name(DEFAULT_GW_CKPT.parent.name)
    if cfg is None:
        ckpt = torch.load(DEFAULT_GW_CKPT, map_location="cpu", weights_only=False)
        cfg = infer_config_from_state_dict(ckpt["state_dict"])
    if cfg is None:
        raise RuntimeError("Could not infer GW architecture from DEFAULT_GW_CKPT.")
    return cfg


def _load_variant_split(
    emb_dir: Path, split: str, variants: set[str]
) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
    return load_embeddings(emb_dir, split, variants)


def _num_corruptions_for_rows(rows: List[dict], side: str) -> List[Optional[int]]:
    cache: Dict[str, dict] = {}
    out: List[Optional[int]] = []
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


def filter_num_corruptions(
    img: np.ndarray,
    txt: np.ndarray,
    rows: list[dict],
    *,
    num_corruptions: int,
    side: str,
    label: str,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    num_corrs = _num_corruptions_for_rows(rows, side)
    idxs = [i for i, n in enumerate(num_corrs) if n == num_corruptions]
    if not idxs:
        raise RuntimeError(f"No rows with num_corruptions={num_corruptions} for {label}.")
    idxs_arr = np.asarray(idxs, dtype=np.int64)
    rows_out = [rows[i] for i in idxs]
    return img[idxs_arr], txt[idxs_arr], rows_out


def train_dynmm_corrupted(
    *,
    emb_dir: Path | None,
    output_dir: Path,
    device: str = "cuda",
    batch_size: int = DEFAULT_DYNMM_BATCH_SIZE,
    stage1_epochs: int = DEFAULT_DYNMM_STAGE1_EPOCHS,
    stage2_epochs: int = DEFAULT_DYNMM_STAGE2_EPOCHS,
    lr: float = DEFAULT_DYNMM_LR,
    weight_decay: float = DEFAULT_DYNMM_WEIGHT_DECAY,
    step_size: int = DEFAULT_DYNMM_STEP_SIZE,
    tau0: float = DEFAULT_DYNMM_TAU0,
    tau_min: float = DEFAULT_DYNMM_TAU_MIN,
    tau_decay: float = DEFAULT_DYNMM_TAU_DECAY,
    dropout: float = DEFAULT_DYNMM_DROPOUT,
    eval_tau: float = DEFAULT_DYNMM_EVAL_TAU,
    probe_hidden_dims: str | list[int] = ",".join(str(x) for x in DEFAULT_PROBE_HIDDEN_DIMS),
    probe_dropout: float = DEFAULT_PROBE_DROPOUT,
    probe_activation: str = DEFAULT_PROBE_ACTIVATION,
    run_name: str = DEFAULT_DYNMM_RUN_NAME,
    seed: int | None = DEFAULT_DYNMM_SEED,
    train_num_corruptions: int | None = None,
    eval_counts: list[int] | None = None,
    eval_splits: tuple[str, ...] = ("train", "val", "test"),
    write_outputs: bool = True,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    if seed is not None:
        _set_seed(seed)
    torch_device = torch.device(device if torch.cuda.is_available() else "cpu")
    emb_dir = _infer_emb_dir(emb_dir)
    print(f"[embeddings] {emb_dir}")

    # Clean rows for label map (matches probe pipeline)
    img_tr_c, txt_tr_c, rows_tr_clean = _load_variant_split(emb_dir, "train", {"clean"})
    img_va_c, txt_va_c, rows_va_clean = _load_variant_split(emb_dir, "val", {"clean"})
    img_te_c, txt_te_c, rows_te_clean = _load_variant_split(emb_dir, "test", {"clean"})

    label_map = build_label_map(rows_tr_clean)
    if write_outputs:
        with (output_dir / "label_map_clean.json").open("w") as f:
            json.dump(label_map, f, indent=2)
    labels_tr_clean = make_label_matrix(rows_tr_clean, label_map)
    labels_va_clean = make_label_matrix(rows_va_clean, label_map)
    labels_te_clean = make_label_matrix(rows_te_clean, label_map)

    split_data: dict[str, dict[str, dict[str, object]]] = {}
    for split in ("train", "val", "test"):
        img_i, txt_i, rows_i = _load_variant_split(emb_dir, split, {"image"})
        img_t, txt_t, rows_t = _load_variant_split(emb_dir, split, {"text"})
        split_data[split] = {
            "image": {"img": img_i, "txt": txt_i, "rows": rows_i},
            "text": {"img": img_t, "txt": txt_t, "rows": rows_t},
        }

    use_clean_train = train_num_corruptions == 0
    if not use_clean_train and train_num_corruptions is not None:
        for side in ["image", "text"]:
            img_tr_s = split_data["train"][side]["img"]
            txt_tr_s = split_data["train"][side]["txt"]
            rows_tr_s = split_data["train"][side]["rows"]
            img_tr_s, txt_tr_s, rows_tr_s = filter_num_corruptions(
                img_tr_s,
                txt_tr_s,
                rows_tr_s,
                num_corruptions=train_num_corruptions,
                side=side,
                label=f"train {side}",
            )
            split_data["train"][side] = {"img": img_tr_s, "txt": txt_tr_s, "rows": rows_tr_s}

    img_tr_i = split_data["train"]["image"]["img"]
    txt_tr_i = split_data["train"]["image"]["txt"]
    rows_tr_i = split_data["train"]["image"]["rows"]
    img_tr_t = split_data["train"]["text"]["img"]
    txt_tr_t = split_data["train"]["text"]["txt"]
    rows_tr_t = split_data["train"]["text"]["rows"]
    img_tr = np.concatenate([img_tr_i, img_tr_t], axis=0)
    txt_tr = np.concatenate([txt_tr_i, txt_tr_t], axis=0)
    rows_tr = rows_tr_i + rows_tr_t

    img_va_i = split_data["val"]["image"]["img"]
    txt_va_i = split_data["val"]["image"]["txt"]
    rows_va_i = split_data["val"]["image"]["rows"]
    img_va_t = split_data["val"]["text"]["img"]
    txt_va_t = split_data["val"]["text"]["txt"]
    rows_va_t = split_data["val"]["text"]["rows"]
    img_va = np.concatenate([img_va_i, img_va_t], axis=0)
    txt_va = np.concatenate([txt_va_i, txt_va_t], axis=0)
    rows_va = rows_va_i + rows_va_t

    img_te_i = split_data["test"]["image"]["img"]
    txt_te_i = split_data["test"]["image"]["txt"]
    rows_te_i = split_data["test"]["image"]["rows"]
    img_te_t = split_data["test"]["text"]["img"]
    txt_te_t = split_data["test"]["text"]["txt"]
    rows_te_t = split_data["test"]["text"]["rows"]
    img_te = np.concatenate([img_te_i, img_te_t], axis=0)
    txt_te = np.concatenate([txt_te_i, txt_te_t], axis=0)
    rows_te = rows_te_i + rows_te_t

    labels_tr = make_label_matrix(rows_tr, label_map)
    labels_va = make_label_matrix(rows_va, label_map)
    labels_te = make_label_matrix(rows_te, label_map)
    if use_clean_train:
        img_tr = img_tr_c
        txt_tr = txt_tr_c
        labels_tr = labels_tr_clean
        img_va = img_va_c
        txt_va = txt_va_c
        labels_va = labels_va_clean

    in_dims = {
        "image_latents": int(img_tr.shape[1]),
        "caption_embeddings": int(txt_tr.shape[1]),
    }

    cfg = _require_gw_cfg()
    arch = cfg["arch"]
    workspace_dim = int(cfg["ws"])
    n_layers = int(cfg["n_layers"])
    hidden_dim = int(cfg["hidden"])
    gw_ckpt = DEFAULT_GW_CKPT

    dynmm = DynMMFusion2(
        in_dims,
        workspace_dim,
        arch=arch,
        n_layers=n_layers,
        hidden=hidden_dim,
        dropout=dropout,
    ).to(torch_device)
    if isinstance(probe_hidden_dims, str):
        hidden_dims = [int(x) for x in probe_hidden_dims.split(",") if x.strip()]
    else:
        hidden_dims = list(probe_hidden_dims)
    probe = build_mlp_probe(
        input_dim=workspace_dim,
        num_labels=len(label_map),
        hidden_dims=hidden_dims,
        dropout=probe_dropout,
        activation=probe_activation,
    ).to(torch_device)

    dynmm_params = count_params(dynmm) + count_params(probe)
    gw_model = build_model(gw_ckpt, in_dims["image_latents"], in_dims["caption_embeddings"])
    gw_params = count_params(gw_model)
    if dynmm_params < gw_params:
        dynmm.param_pad = ParamPad(gw_params - dynmm_params).to(torch_device)
        dynmm_params = count_params(dynmm) + count_params(probe)

    print(f"[params] DynMM+probe: {dynmm_params}")
    print(f"[params] GW model:    {gw_params}")

    train_loader = _make_loader(img_tr, txt_tr, labels_tr, batch_size, shuffle=True)

    if stage1_epochs > 0:
        _train_stage1(
            dynmm,
            probe,
            train_loader,
            epochs=stage1_epochs,
            lr=lr,
            weight_decay=weight_decay,
            step_size=step_size,
            device=torch_device,
        )
    if stage2_epochs > 0:
        _train_stage2(
            dynmm,
            probe,
            train_loader,
            epochs=stage2_epochs,
            lr=lr,
            weight_decay=weight_decay,
            step_size=step_size,
            tau0=tau0,
            tau_min=tau_min,
            tau_decay=tau_decay,
            device=torch_device,
        )

    counts = eval_counts if eval_counts is not None else [0, 1, 2, 3, 4]
    clean_by_split = {
        "train": {"img": img_tr_c, "txt": txt_tr_c, "labels": labels_tr_clean},
        "val": {"img": img_va_c, "txt": txt_va_c, "labels": labels_va_clean},
        "test": {"img": img_te_c, "txt": txt_te_c, "labels": labels_te_clean},
    }

    split_results: dict[str, dict] = {}
    for split in eval_splits:
        results = {}
        per_method = {}
        per_num = {}
        clean_data = clean_by_split[split]

        for side in ["image", "text"]:
            img_side = split_data[split][side]["img"]
            txt_side = split_data[split][side]["txt"]
            rows_side = split_data[split][side]["rows"]
            labels_side = make_label_matrix(rows_side, label_map)
            f_dyn = _eval_f1(
                dynmm,
                probe,
                img_side,
                txt_side,
                labels_side,
                batch_size=batch_size,
                device=torch_device,
                tau=eval_tau,
                hard=True,
                fixedshared=False,
            )
            f_fixed = _eval_f1(
                dynmm,
                probe,
                img_side,
                txt_side,
                labels_side,
                batch_size=batch_size,
                device=torch_device,
                tau=eval_tau,
                hard=True,
                fixedshared=True,
            )
            oracle_domain = "text" if side == "image" else "image"
            f_oracle = _eval_f1(
                dynmm,
                probe,
                img_side,
                txt_side,
                labels_side,
                batch_size=batch_size,
                device=torch_device,
                tau=eval_tau,
                hard=True,
                oracle_domain=oracle_domain,
            )
            results[side] = {"dynmm_f1": f_dyn, "fixedshared_f1": f_fixed, "oracle_f1": f_oracle}

            per_num_scores = {}
            num_corrs = _num_corruptions_for_rows(rows_side, side)
            for count in counts:
                if count == 0:
                    f_dyn_c = _eval_f1(
                        dynmm,
                        probe,
                        clean_data["img"],
                        clean_data["txt"],
                        clean_data["labels"],
                        batch_size=batch_size,
                        device=torch_device,
                        tau=eval_tau,
                        hard=True,
                        fixedshared=False,
                    )
                    f_fixed_c = _eval_f1(
                        dynmm,
                        probe,
                        clean_data["img"],
                        clean_data["txt"],
                        clean_data["labels"],
                        batch_size=batch_size,
                        device=torch_device,
                        tau=eval_tau,
                        hard=True,
                        fixedshared=True,
                    )
                    f_oracle_c = _eval_f1(
                        dynmm,
                        probe,
                        clean_data["img"],
                        clean_data["txt"],
                        clean_data["labels"],
                        batch_size=batch_size,
                        device=torch_device,
                        tau=eval_tau,
                        hard=True,
                        oracle_domain=oracle_domain,
                    )
                    per_num_scores[str(count)] = {
                        "count": int(clean_data["labels"].shape[0]),
                        "dynmm_f1": f_dyn_c,
                        "fixedshared_f1": f_fixed_c,
                        "oracle_f1": f_oracle_c,
                    }
                    continue
                idxs = [i for i, n in enumerate(num_corrs) if n == count]
                if not idxs:
                    per_num_scores[str(count)] = {
                        "count": 0,
                        "dynmm_f1": float("nan"),
                        "fixedshared_f1": float("nan"),
                        "oracle_f1": float("nan"),
                    }
                    continue
                idxs_arr = np.asarray(idxs, dtype=np.int64)
                per_num_scores[str(count)] = {
                    "count": int(len(idxs_arr)),
                    "dynmm_f1": _eval_f1(
                        dynmm,
                        probe,
                        img_side[idxs_arr],
                        txt_side[idxs_arr],
                        labels_side[idxs_arr],
                        batch_size=batch_size,
                        device=torch_device,
                        tau=eval_tau,
                        hard=True,
                        fixedshared=False,
                    ),
                    "fixedshared_f1": _eval_f1(
                        dynmm,
                        probe,
                        img_side[idxs_arr],
                        txt_side[idxs_arr],
                        labels_side[idxs_arr],
                        batch_size=batch_size,
                        device=torch_device,
                        tau=eval_tau,
                        hard=True,
                        fixedshared=True,
                    ),
                    "oracle_f1": _eval_f1(
                        dynmm,
                        probe,
                        img_side[idxs_arr],
                        txt_side[idxs_arr],
                        labels_side[idxs_arr],
                        batch_size=batch_size,
                        device=torch_device,
                        tau=eval_tau,
                        hard=True,
                        oracle_domain=oracle_domain,
                    ),
                }
            per_num[side] = per_num_scores

            method_key = "image_method" if side == "image" else "text_method"
            groups = group_indices_by_method(rows_side, method_key)
            method_scores = {}
            for method, idxs in sorted(groups.items()):
                idxs_arr = np.asarray(idxs, dtype=np.int64)
                f_dyn_m = _eval_f1(
                    dynmm,
                    probe,
                    img_side[idxs_arr],
                    txt_side[idxs_arr],
                    labels_side[idxs_arr],
                    batch_size=batch_size,
                    device=torch_device,
                    tau=eval_tau,
                    hard=True,
                    fixedshared=False,
                )
                method_scores[method] = {"dynmm_f1": f_dyn_m}
            per_method[side] = method_scores

        split_results[split] = {
            "results": results,
            "per_num": per_num,
            "per_method": per_method,
        }

    clean_f1_dynmm = _eval_f1(
        dynmm,
        probe,
        img_te_c,
        txt_te_c,
        labels_te_clean,
        batch_size=batch_size,
        device=torch_device,
        tau=eval_tau,
        hard=True,
        fixedshared=False,
    )

    if write_outputs:
        test_results = split_results.get("test", {})
        results_out = dict(test_results.get("results", {}))
        results_out["clean_dynmm_f1"] = clean_f1_dynmm
        with (output_dir / "attention_vs_fixedshared.json").open("w") as f:
            json.dump(results_out, f, indent=2)
        with (output_dir / "attention_vs_fixedshared_by_num.json").open("w") as f:
            json.dump(test_results.get("per_num", {}), f, indent=2)
        with (output_dir / "attention_vs_fixedshared_per_method.json").open("w") as f:
            json.dump(test_results.get("per_method", {}), f, indent=2)

        state = {
            "dynmm_state_dict": dynmm.state_dict(),
            "probe_state_dict": probe.state_dict(),
            "config": {
                "arch": arch,
                "workspace_dim": workspace_dim,
                "n_layers": n_layers,
                "hidden_dim": hidden_dim,
                "dropout": dropout,
                "probe_hidden_dims": hidden_dims,
                "probe_dropout": probe_dropout,
                "probe_activation": probe_activation,
                "stage1_epochs": stage1_epochs,
                "stage2_epochs": stage2_epochs,
                "lr": lr,
                "weight_decay": weight_decay,
                "tau0": tau0,
                "tau_min": tau_min,
                "tau_decay": tau_decay,
                "eval_tau": eval_tau,
                "gw_ckpt": str(gw_ckpt),
            },
            "param_counts": {"dynmm_probe": dynmm_params, "gw_model": gw_params},
        }
        torch.save(state, output_dir / f"dynmm_state_{run_name}.pt")

        plot_dir = Path("plots")
        plot_dir.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(16, 5), sharey=True)
        plot_cfg = {"image": axes[0], "text": axes[1]}
        plot_counts = [c for c in counts if c != 0]
        per_num_plot = test_results.get("per_num", {})
        for side, ax in plot_cfg.items():
            num_scores = per_num_plot.get(side, {})
            labels = [str(c) for c in plot_counts]
            dyn_vals = [num_scores.get(str(c), {}).get("dynmm_f1", float("nan")) for c in plot_counts]
            fixed_vals = [num_scores.get(str(c), {}).get("fixedshared_f1", float("nan")) for c in plot_counts]
            oracle_vals = [num_scores.get(str(c), {}).get("oracle_f1", float("nan")) for c in plot_counts]
            x = np.arange(len(labels))
            width = 0.25
            ax.bar(x - width, fixed_vals, width, label="FixedShared", color="#FF7F0E")
            ax.bar(x, dyn_vals, width, label="DynMM", color="#1F77B4")
            ax.bar(x + width, oracle_vals, width, label="OracleClean", color="#2CA02C")
            chance = chance_f1_mean(
                torch.from_numpy(labels_tr_clean),
                torch.from_numpy(make_label_matrix(rows_te_i if side == "image" else rows_te_t, label_map)),
                multilabel=True,
                use_mean_accuracy=True,
            )
            ax.axhline(chance, color="#666666", linestyle="--", linewidth=1.5, label="chance")
            ax.axhline(clean_f1_dynmm, color="#2CA02C", linestyle="-", linewidth=1.5, label="clean")
            ax.set_xticks(x, labels, rotation=0)
            ax.set_title(f"{side} corruption (test)")
            ax.set_ylabel("F1 mean" if side == "image" else "")
            ax.legend(loc="lower right")

        fig.tight_layout()
        plot_path = plot_dir / f"probe_dynmm_corruption_breakdown_{run_name}.png"
        fig.savefig(plot_path, dpi=200)
        plt.close(fig)

        print(json.dumps(test_results.get("results", {}), indent=2))
        print(f"Wrote {output_dir / 'attention_vs_fixedshared.json'}")
        print(f"Wrote {output_dir / 'attention_vs_fixedshared_by_num.json'}")
        print(f"Wrote {output_dir / 'attention_vs_fixedshared_per_method.json'}")
        print(f"Wrote {output_dir / f'dynmm_state_{run_name}.pt'}")
        print(f"Wrote {plot_path}")

    return {
        "split_results": split_results,
        "clean_dynmm_f1": clean_f1_dynmm,
        "train_num_corruptions": train_num_corruptions,
        "seed": seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb-dir", type=Path, default=None)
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
    parser.add_argument("--dropout", type=float, default=DEFAULT_DYNMM_DROPOUT)
    parser.add_argument("--eval-tau", type=float, default=DEFAULT_DYNMM_EVAL_TAU)
    parser.add_argument(
        "--probe-hidden-dims",
        type=str,
        default=",".join(str(x) for x in DEFAULT_PROBE_HIDDEN_DIMS),
    )
    parser.add_argument("--probe-dropout", type=float, default=DEFAULT_PROBE_DROPOUT)
    parser.add_argument("--probe-activation", type=str, default=DEFAULT_PROBE_ACTIVATION)
    parser.add_argument("--run-name", type=str, default=DEFAULT_DYNMM_RUN_NAME)
    parser.add_argument("--seed", type=int, default=DEFAULT_DYNMM_SEED)
    parser.add_argument(
        "--train-num-corruptions",
        type=int,
        default=None,
        choices=[0, 1, 2, 3, 4],
        help="Filter train data to a specific num_corruptions; default uses all.",
    )
    args = parser.parse_args()

    train_dynmm_corrupted(
        emb_dir=args.emb_dir,
        output_dir=args.output_dir,
        device=args.device,
        batch_size=args.batch_size,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        step_size=args.step_size,
        tau0=args.tau0,
        tau_min=args.tau_min,
        tau_decay=args.tau_decay,
        dropout=args.dropout,
        eval_tau=args.eval_tau,
        probe_hidden_dims=args.probe_hidden_dims,
        probe_dropout=args.probe_dropout,
        probe_activation=args.probe_activation,
        run_name=args.run_name,
        seed=args.seed,
        train_num_corruptions=args.train_num_corruptions,
        eval_counts=[1, 2, 3, 4],
        eval_splits=("test",),
        write_outputs=True,
    )


if __name__ == "__main__":
    main()
