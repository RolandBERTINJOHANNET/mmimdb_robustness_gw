#!/usr/bin/env python3
"""
Train a 2-modality GMU on corrupted MM-IMDb embeddings (end-to-end, single stage).
Defaults are centralized in training_defaults.py as the canonical GMU recipe.

- Fresh per-mod encoders (MLP/ResMLP) to workspace_dim.
- GMU fusion with per-mod sigmoids and tanh projections (no third/attr stream).
- Multilabel BCE loss; macro F1 reporting.
- Uses the same corrupted-embedding protocol and artifacts as DynMM:
  * clean/image/text variants; per-method breakdown; chance + clean baselines in plot.
  * Outputs: label map JSON, overall results JSON, per-method JSON, state dict, plot.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchmetrics.classification import F1Score

from probe_defaults import (
    DEFAULT_GW_CKPT,
    DEFAULT_PROBE_ACTIVATION,
    DEFAULT_PROBE_DROPOUT,
    DEFAULT_PROBE_HIDDEN_DIMS,
)
from training_defaults import (
    DEFAULT_GMU_BATCH_SIZE,
    DEFAULT_GMU_DROPOUT,
    DEFAULT_GMU_EPOCHS,
    DEFAULT_GMU_LR,
    DEFAULT_GMU_RUN_NAME,
    DEFAULT_GMU_SCHEDULER,
    DEFAULT_GMU_SEED,
    DEFAULT_GMU_STEP_SIZE,
    DEFAULT_GMU_WEIGHT_DECAY,
)
from probe_gw_latents import (
    build_label_map,
    build_model,
    chance_f1_mean,
    group_indices_by_method,
    infer_config_from_state_dict,
    load_embeddings,
    make_label_matrix,
    parse_config_from_name,
)
from probe_mlp import build_mlp_probe


# -----------------------------------------------------------------------------#
# Utils
# -----------------------------------------------------------------------------#
def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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

    try:
        from dataset import CORRUPTED_EMB_DIR

        if _has_embeddings(CORRUPTED_EMB_DIR):
            return CORRUPTED_EMB_DIR
    except Exception:
        pass

    candidates = []
    for cand in Path.cwd().glob("corrupted_embeddings*"):
        if cand.is_dir() and _has_embeddings(cand):
            candidates.append(cand)
    if candidates:
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[0]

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


def _make_loader(
    img: np.ndarray, txt: np.ndarray, labels: np.ndarray, batch_size: int, shuffle: bool
) -> DataLoader:
    ds = TensorDataset(
        torch.from_numpy(img).to(torch.float32),
        torch.from_numpy(txt).to(torch.float32),
        torch.from_numpy(labels).to(torch.float32),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


# -----------------------------------------------------------------------------#
# Model components
# -----------------------------------------------------------------------------#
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
        self.D = D
        self.enc = nn.ModuleDict(
            {
                "image_latents": make_encoder(in_dims["image_latents"], D, n_layers, hidden, dropout, arch),
                "caption_embeddings": make_encoder(in_dims["caption_embeddings"], D, n_layers, hidden, dropout, arch),
            }
        )
        self.W_v = nn.Linear(D, D, bias=True)
        self.W_t = nn.Linear(D, D, bias=True)
        # Single tied gate (paper eq. 2): z in [0,1]^D, complements (1 - z) for the other mod.
        self.gate_gen = nn.Linear(2 * D, D, bias=True)
        self.sigmoid = nn.Sigmoid()

    def encode(self, x: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        v = self.enc["image_latents"](x["image_latents"])
        t = self.enc["caption_embeddings"](x["caption_embeddings"])
        return v, t

    def forward(self, x: Dict[str, torch.Tensor]) -> torch.Tensor:
        v, t = self.encode(x)
        concat = torch.cat([v, t], dim=1)  # (B, 2D)
        z = self.sigmoid(self.gate_gen(concat))  # (B, D)
        y_v = torch.tanh(self.W_v(v))
        y_t = torch.tanh(self.W_t(t))
        fused = z * y_v + (1 - z) * y_t
        return fused


# -----------------------------------------------------------------------------#
# Train / Eval
# -----------------------------------------------------------------------------#
def _train_epoch(
    model: GMUFusion2,
    probe: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    loss_fn: nn.Module,
    optim: torch.optim.Optimizer,
) -> None:
    model.train()
    probe.train()
    for img, txt, labels in loader:
        img = img.to(device)
        txt = txt.to(device)
        labels = labels.to(device)
        fused = model({"image_latents": img, "caption_embeddings": txt})
        logits = probe(fused)
        loss = loss_fn(logits, labels)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()


def _eval_f1(
    model: GMUFusion2,
    probe: nn.Module,
    img: np.ndarray,
    txt: np.ndarray,
    labels: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
    fixedshared: bool = False,
    oracle_domain: str | None = None,
) -> float:
    f1 = F1Score(task="multilabel", num_labels=labels.shape[1], average="macro").to(device)
    loader = _make_loader(img, txt, labels, batch_size=batch_size, shuffle=False)
    model.eval()
    probe.eval()
    with torch.inference_mode():
        for img_b, txt_b, yb in loader:
            img_b = img_b.to(device)
            txt_b = txt_b.to(device)
            yb = yb.to(device)
            if oracle_domain is not None:
                v, t = model.encode({"image_latents": img_b, "caption_embeddings": txt_b})
                fused = v if oracle_domain == "image" else t
            elif fixedshared:
                v, t = model.encode({"image_latents": img_b, "caption_embeddings": txt_b})
                fused = (v + t) / 2.0
            else:
                fused = model({"image_latents": img_b, "caption_embeddings": txt_b})
            logits = probe(fused)
            preds = (torch.sigmoid(logits) > 0.5).to(torch.int64)
            f1.update(preds, yb.to(torch.int64))
    return float(f1.compute().cpu().item())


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


# -----------------------------------------------------------------------------#
# Public API
# -----------------------------------------------------------------------------#
def train_gmu_corrupted(
    *,
    emb_dir: Path | None,
    output_dir: Path,
    device: str = "cuda",
    batch_size: int = DEFAULT_GMU_BATCH_SIZE,
    epochs: int = DEFAULT_GMU_EPOCHS,
    lr: float = DEFAULT_GMU_LR,
    weight_decay: float = DEFAULT_GMU_WEIGHT_DECAY,
    scheduler: str = DEFAULT_GMU_SCHEDULER,
    step_size: int = DEFAULT_GMU_STEP_SIZE,
    gamma: float = 0.2,
    dropout: float = DEFAULT_GMU_DROPOUT,
    probe_hidden_dims: str | list[int] = ",".join(str(x) for x in DEFAULT_PROBE_HIDDEN_DIMS),
    probe_dropout: float = DEFAULT_PROBE_DROPOUT,
    probe_activation: str = DEFAULT_PROBE_ACTIVATION,
    run_name: str = DEFAULT_GMU_RUN_NAME,
    seed: int | None = DEFAULT_GMU_SEED,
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

    cfg = _require_gw_cfg()
    arch = cfg["arch"]
    workspace_dim = int(cfg["ws"])
    n_layers = int(cfg["n_layers"])
    hidden_dim = int(cfg["hidden"])
    gw_ckpt = DEFAULT_GW_CKPT

    # Clean rows for label map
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

    gw_model = build_model(gw_ckpt, in_dims["image_latents"], in_dims["caption_embeddings"])
    gw_enc_params = count_params(gw_model.gw_mod.gw_encoders)
    if isinstance(probe_hidden_dims, str):
        hidden_dims = [int(x) for x in probe_hidden_dims.split(",") if x.strip()]
    else:
        hidden_dims = list(probe_hidden_dims)
    probe_tmp = build_mlp_probe(
        input_dim=workspace_dim,
        num_labels=len(label_map),
        hidden_dims=hidden_dims,
        dropout=probe_dropout,
        activation=probe_activation,
    )
    target_params = gw_enc_params + count_params(probe_tmp)

    model = GMUFusion2(
        in_dims,
        workspace_dim,
        arch=arch,
        n_layers=n_layers,
        hidden=hidden_dim,
        dropout=dropout,
    ).to(torch_device)
    probe = build_mlp_probe(
        input_dim=workspace_dim,
        num_labels=len(label_map),
        hidden_dims=hidden_dims,
        dropout=probe_dropout,
        activation=probe_activation,
    ).to(torch_device)

    gmu_params = count_params(model) + count_params(probe)

    params = list(model.parameters()) + list(probe.parameters())
    optim = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if scheduler == "cosine":
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=max(1, epochs))
    elif scheduler == "step":
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optim, step_size=step_size, gamma=gamma)
    else:
        lr_scheduler = None
    loss_fn = nn.BCEWithLogitsLoss()

    train_loader = _make_loader(img_tr, txt_tr, labels_tr, batch_size, shuffle=True)

    for ep in range(1, epochs + 1):
        _train_epoch(model, probe, train_loader, device=torch_device, loss_fn=loss_fn, optim=optim)
        if lr_scheduler is not None:
            lr_scheduler.step()
        val_f1 = _eval_f1(
            model, probe, img_va, txt_va, labels_va, batch_size=batch_size, device=torch_device
        )
        print(f"[ep {ep:02d}] val macro-F1: {val_f1:.4f}")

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
            f_gmu = _eval_f1(
                model,
                probe,
                img_side,
                txt_side,
                labels_side,
                batch_size=batch_size,
                device=torch_device,
            )
            f_fixed = _eval_f1(
                model,
                probe,
                img_side,
                txt_side,
                labels_side,
                batch_size=batch_size,
                device=torch_device,
                fixedshared=True,
            )
            oracle_domain = "text" if side == "image" else "image"
            f_oracle = _eval_f1(
                model,
                probe,
                img_side,
                txt_side,
                labels_side,
                batch_size=batch_size,
                device=torch_device,
                oracle_domain=oracle_domain,
            )
            results[side] = {"gmu_f1": f_gmu, "fixedshared_f1": f_fixed, "oracle_f1": f_oracle}

            per_num_scores = {}
            num_corrs = _num_corruptions_for_rows(rows_side, side)
            for count in counts:
                if count == 0:
                    f_gmu_c = _eval_f1(
                        model,
                        probe,
                        clean_data["img"],
                        clean_data["txt"],
                        clean_data["labels"],
                        batch_size=batch_size,
                        device=torch_device,
                    )
                    f_fixed_c = _eval_f1(
                        model,
                        probe,
                        clean_data["img"],
                        clean_data["txt"],
                        clean_data["labels"],
                        batch_size=batch_size,
                        device=torch_device,
                        fixedshared=True,
                    )
                    f_oracle_c = _eval_f1(
                        model,
                        probe,
                        clean_data["img"],
                        clean_data["txt"],
                        clean_data["labels"],
                        batch_size=batch_size,
                        device=torch_device,
                        oracle_domain=oracle_domain,
                    )
                    per_num_scores[str(count)] = {
                        "count": int(clean_data["labels"].shape[0]),
                        "gmu_f1": f_gmu_c,
                        "fixedshared_f1": f_fixed_c,
                        "oracle_f1": f_oracle_c,
                    }
                    continue
                idxs = [i for i, n in enumerate(num_corrs) if n == count]
                if not idxs:
                    per_num_scores[str(count)] = {
                        "count": 0,
                        "gmu_f1": float("nan"),
                        "fixedshared_f1": float("nan"),
                        "oracle_f1": float("nan"),
                    }
                    continue
                idxs_arr = np.asarray(idxs, dtype=np.int64)
                per_num_scores[str(count)] = {
                    "count": int(len(idxs_arr)),
                    "gmu_f1": _eval_f1(
                        model,
                        probe,
                        img_side[idxs_arr],
                        txt_side[idxs_arr],
                        labels_side[idxs_arr],
                        batch_size=batch_size,
                        device=torch_device,
                    ),
                    "fixedshared_f1": _eval_f1(
                        model,
                        probe,
                        img_side[idxs_arr],
                        txt_side[idxs_arr],
                        labels_side[idxs_arr],
                        batch_size=batch_size,
                        device=torch_device,
                        fixedshared=True,
                    ),
                    "oracle_f1": _eval_f1(
                        model,
                        probe,
                        img_side[idxs_arr],
                        txt_side[idxs_arr],
                        labels_side[idxs_arr],
                        batch_size=batch_size,
                        device=torch_device,
                        oracle_domain=oracle_domain,
                    ),
                }
            per_num[side] = per_num_scores

            method_key = "image_method" if side == "image" else "text_method"
            groups = group_indices_by_method(rows_side, method_key)
            method_scores = {}
            for method, idxs in sorted(groups.items()):
                idxs_arr = np.asarray(idxs, dtype=np.int64)
                f_gmu_m = _eval_f1(
                    model,
                    probe,
                    img_side[idxs_arr],
                    txt_side[idxs_arr],
                    labels_side[idxs_arr],
                    batch_size=batch_size,
                    device=torch_device,
                )
                method_scores[method] = {"gmu_f1": f_gmu_m}
            per_method[side] = method_scores

        split_results[split] = {
            "results": results,
            "per_num": per_num,
            "per_method": per_method,
        }

    clean_f1_gmu = _eval_f1(
        model,
        probe,
        img_te_c,
        txt_te_c,
        labels_te_clean,
        batch_size=batch_size,
        device=torch_device,
    )

    if write_outputs:
        test_results = split_results.get("test", {})
        results_out = dict(test_results.get("results", {}))
        results_out["clean_gmu_f1"] = clean_f1_gmu
        with (output_dir / "gmu_results.json").open("w") as f:
            json.dump(results_out, f, indent=2)
        with (output_dir / "gmu_results_per_method.json").open("w") as f:
            json.dump(test_results.get("per_method", {}), f, indent=2)
        with (output_dir / "gmu_results_by_num.json").open("w") as f:
            json.dump(test_results.get("per_num", {}), f, indent=2)

        param_counts = {
            "gmu_probe": gmu_params,
            "gw_encoders": gw_enc_params,
            "gw_target": target_params,
        }
        state = {
            "gmu_state_dict": model.state_dict(),
            "probe_state_dict": probe.state_dict(),
            "config": {
                "arch": arch,
                "workspace_dim": workspace_dim,
                "n_layers": n_layers,
                "hidden_dim": hidden_dim,
                "dropout": dropout,
                "epochs": epochs,
                "lr": lr,
                "weight_decay": weight_decay,
                "step_size": step_size,
                "gamma": gamma,
                "scheduler": scheduler,
                "batch_size": batch_size,
                "probe_hidden_dims": hidden_dims,
                "probe_dropout": probe_dropout,
                "probe_activation": probe_activation,
                "gw_ckpt": str(gw_ckpt),
                "run_name": run_name,
                "seed": seed,
            },
            "param_counts": param_counts,
        }
        torch.save(state, output_dir / f"gmu_state_{run_name}.pt")

        plot_dir = Path("plots")
        plot_dir.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(16, 5), sharey=True)
        plot_cfg = {"image": axes[0], "text": axes[1]}
        plot_counts = [c for c in counts if c != 0]
        per_num_plot = test_results.get("per_num", {})
        for side, ax in plot_cfg.items():
            num_scores = per_num_plot.get(side, {})
            labels = [str(c) for c in plot_counts]
            gmu_vals = [num_scores.get(str(c), {}).get("gmu_f1", float("nan")) for c in plot_counts]
            fixed_vals = [num_scores.get(str(c), {}).get("fixedshared_f1", float("nan")) for c in plot_counts]
            oracle_vals = [num_scores.get(str(c), {}).get("oracle_f1", float("nan")) for c in plot_counts]
            x = np.arange(len(labels))
            width = 0.25
            ax.bar(x - width, fixed_vals, width, label="FixedShared", color="#FF7F0E")
            ax.bar(x, gmu_vals, width, label="GMU", color="#D62728")
            ax.bar(x + width, oracle_vals, width, label="OracleClean", color="#2CA02C")
            chance = chance_f1_mean(
                torch.from_numpy(labels_tr_clean),
                torch.from_numpy(make_label_matrix(rows_te_i if side == "image" else rows_te_t, label_map)),
                multilabel=True,
                use_mean_accuracy=True,
            )
            ax.axhline(chance, color="#666666", linestyle="--", linewidth=1.5, label="chance")
            ax.axhline(clean_f1_gmu, color="#2CA02C", linestyle="-", linewidth=1.5, label="clean")
            ax.set_xticks(x, labels, rotation=0)
            ax.set_title(f"{side} corruption (test)")
            ax.set_ylabel("F1 mean" if side == "image" else "")
            ax.legend(loc="lower right")

        fig.tight_layout()
        plot_path = plot_dir / f"probe_gmu_corruption_breakdown_{run_name}.png"
        fig.savefig(plot_path, dpi=200)
        plt.close(fig)

        print(json.dumps(test_results.get("results", {}), indent=2))
        print(f"Wrote {output_dir / 'gmu_results.json'}")
        print(f"Wrote {output_dir / 'gmu_results_per_method.json'}")
        print(f"Wrote {output_dir / 'gmu_results_by_num.json'}")
        print(f"Wrote {output_dir / f'gmu_state_{run_name}.pt'}")
        print(f"Wrote {plot_path}")

    return {
        "split_results": split_results,
        "clean_gmu_f1": clean_f1_gmu,
        "train_num_corruptions": train_num_corruptions,
        "seed": seed,
    }


# -----------------------------------------------------------------------------#
# Main
# -----------------------------------------------------------------------------#
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb-dir", type=Path, default=None)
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
    parser.add_argument("--run-name", type=str, default=DEFAULT_GMU_RUN_NAME)
    parser.add_argument("--seed", type=int, default=DEFAULT_GMU_SEED)
    parser.add_argument(
        "--train-num-corruptions",
        type=int,
        default=None,
        choices=[0, 1, 2, 3, 4],
        help="Filter train data to a specific num_corruptions; default uses all.",
    )
    args = parser.parse_args()

    train_gmu_corrupted(
        emb_dir=args.emb_dir,
        output_dir=args.output_dir,
        device=args.device,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        scheduler=args.scheduler,
        step_size=args.step_size,
        gamma=args.gamma,
        dropout=args.dropout,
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
