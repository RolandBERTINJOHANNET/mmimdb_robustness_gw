#!/usr/bin/env python3
"""
L3O random-attention baseline:
  - Train the probe on clean embeddings with FixedShared selection (all labels).
  - Evaluate with RandomSelection (no learned params) on corrupted test sets.
  - Fill the train_task x eval_task grid; values repeat across train_task rows (no task-specific training).
  - Save per-side results and per-num_corruptions buckets for compatibility with other L3O plots.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchmetrics.classification import F1Score
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
import sys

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
from training_defaults import DEFAULT_ATTENTION_BATCH_SIZE, DEFAULT_ATTENTION_RANDOM_TEMPERATURE
from probe_mlp import train_mlp_probe
from shimmer.modules.selection import FixedSharedSelection, RandomSelection
from probe_gw_latents import build_label_map, load_embeddings, make_label_matrix, build_model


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


def _make_loader(
    img: np.ndarray, txt: np.ndarray, labels: np.ndarray, batch_size: int, shuffle: bool
) -> DataLoader:
    ds = TensorDataset(
        torch.from_numpy(img).to(torch.float32),
        torch.from_numpy(txt).to(torch.float32),
        torch.from_numpy(labels).to(torch.float32),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def _fuse_latents(
    model,
    img: np.ndarray,
    txt: np.ndarray,
    selection,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    out = []
    for i in range(0, len(img), batch_size):
        img_b = torch.from_numpy(img[i : i + batch_size]).to(device)
        txt_b = torch.from_numpy(txt[i : i + batch_size]).to(device)
        with torch.inference_mode():
            fused = model.gw_mod.encode_and_fuse(
                {"image_latents": img_b, "caption_embeddings": txt_b}, selection
            )
        out.append(fused.cpu())
    return torch.cat(out, dim=0)


def _eval_f1_subset(
    probe: nn.Module,
    fused: torch.Tensor,
    labels: torch.Tensor,
    label_idxs: List[int],
    device: torch.device,
    batch_size: int,
) -> float:
    num_labels = len(label_idxs)
    f1 = F1Score(task="multilabel", num_labels=num_labels, average="macro").to(device)
    probe.eval()
    with torch.inference_mode():
        for i in range(0, fused.shape[0], batch_size):
            xb = fused[i : i + batch_size].to(device)
            yb = labels[i : i + batch_size][:, label_idxs].to(device)
            logits = probe(xb)[:, label_idxs]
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_GW_CKPT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_ATTENTION_BATCH_SIZE)
    parser.add_argument("--probe-epochs", type=int, default=DEFAULT_PROBE_EPOCHS)
    parser.add_argument("--probe-lr", type=float, default=DEFAULT_PROBE_LR)
    parser.add_argument("--probe-weight-decay", type=float, default=DEFAULT_PROBE_WEIGHT_DECAY)
    parser.add_argument(
        "--probe-hidden-dims",
        type=str,
        default=",".join(str(x) for x in DEFAULT_PROBE_HIDDEN_DIMS),
    )
    parser.add_argument("--probe-dropout", type=float, default=DEFAULT_PROBE_DROPOUT)
    parser.add_argument("--probe-activation", type=str, default=DEFAULT_PROBE_ACTIVATION)
    parser.add_argument("--probe-batch-size", type=int, default=DEFAULT_PROBE_BATCH_SIZE)
    parser.add_argument("--n-tasks", type=int, default=4)
    parser.add_argument("--run-name", type=str, default="l3o_random_attention")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--emb-dir", type=Path, default=None, help="Override embeddings directory")
    parser.add_argument("--random-temperature", type=float, default=DEFAULT_ATTENTION_RANDOM_TEMPERATURE)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    _set_seed(args.seed)
    emb_dir = _require_emb_dir(args.emb_dir)
    print(f"[embeddings] {emb_dir}")

    # Load clean splits for probe training
    img_tr_c, txt_tr_c, rows_tr_c = load_embeddings(emb_dir, "train", {"clean"})
    img_va_c, txt_va_c, rows_va_c = load_embeddings(emb_dir, "val", {"clean"})
    img_te_c, txt_te_c, rows_te_c = load_embeddings(emb_dir, "test", {"clean"})

    label_map = build_label_map(rows_tr_c)
    label_splits = _split_label_indices(label_map, args.n_tasks)

    (args.output_dir / "label_map_clean.json").write_text(
        json.dumps(label_map, indent=2), encoding="utf-8"
    )
    (args.output_dir / "label_splits.json").write_text(
        json.dumps({"n_tasks": args.n_tasks, "splits": label_splits}, indent=2), encoding="utf-8"
    )

    labels_tr_c = torch.from_numpy(make_label_matrix(rows_tr_c, label_map))
    labels_va_c = torch.from_numpy(make_label_matrix(rows_va_c, label_map))
    labels_te_c = torch.from_numpy(make_label_matrix(rows_te_c, label_map))

    # GW model (frozen)
    model = build_model(args.ckpt, img_tr_c.shape[1], txt_tr_c.shape[1]).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Fused latents for probe training (clean, FixedShared)
    fixed_sel = FixedSharedSelection().to(device)
    fused_tr = _fuse_latents(model, img_tr_c, txt_tr_c, fixed_sel, device, args.batch_size)
    fused_va = _fuse_latents(model, img_va_c, txt_va_c, fixed_sel, device, args.batch_size)
    fused_te = _fuse_latents(model, img_te_c, txt_te_c, fixed_sel, device, args.batch_size)

    # Train MLP probe on clean (all labels)
    hidden_dims = parse_hidden_dims(args.probe_hidden_dims)
    probe, _ = train_mlp_probe(
        fused_tr.to(torch.float32),
        labels_tr_c.to(torch.float32),
        fused_va.to(torch.float32),
        labels_va_c.to(torch.float32),
        hidden_dims=hidden_dims,
        dropout=args.probe_dropout,
        activation=args.probe_activation,
        epochs=args.probe_epochs,
        lr=args.probe_lr,
        weight_decay=args.probe_weight_decay,
        batch_size=args.probe_batch_size,
        device=device,
    )
    for p in probe.parameters():
        p.requires_grad_(False)
    probe.eval()

    # Corrupted test sets (image/text)
    img_te_i, txt_te_i, rows_te_i = load_embeddings(emb_dir, "test", {"image"})
    img_te_t, txt_te_t, rows_te_t = load_embeddings(emb_dir, "test", {"text"})
    img_te_i, txt_te_i, rows_te_i = _filter_num_corruptions(img_te_i, txt_te_i, rows_te_i, "image", target=4)
    img_te_t, txt_te_t, rows_te_t = _filter_num_corruptions(img_te_t, txt_te_t, rows_te_t, "text", target=4)
    labels_te_i = torch.from_numpy(make_label_matrix(rows_te_i, label_map))
    labels_te_t = torch.from_numpy(make_label_matrix(rows_te_t, label_map))

    random_sel = RandomSelection(temperature=args.random_temperature).to(device)
    groups_img = {4: list(range(len(rows_te_i)))}  # only num_corruptions=4
    groups_txt = {4: list(range(len(rows_te_t)))}  # only num_corruptions=4

    results: Dict[str, Dict[str, Dict[str, float]]] = {"image": {}, "text": {}}
    per_num: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {"image": {}, "text": {}}

    train_tasks = list(range(args.n_tasks))
    # Evaluate once, reuse for all train_task rows (random attention has no per-task training)
    fused_img = _fuse_latents(model, img_te_i, txt_te_i, random_sel, device, args.batch_size)
    fused_txt = _fuse_latents(model, img_te_t, txt_te_t, random_sel, device, args.batch_size)

    for task_idx in train_tasks:
        train_key = f"train_task_{task_idx}"
        results["image"][train_key] = {}
        results["text"][train_key] = {}
        per_num["image"][train_key] = {}
        per_num["text"][train_key] = {}

        for eval_idx, eval_label_idxs in enumerate(label_splits):
            eval_key = f"eval_task_{eval_idx}"
            results["image"][train_key][eval_key] = _eval_f1_subset(
                probe, fused_img, labels_te_i, eval_label_idxs, device, args.batch_size
            )
            results["text"][train_key][eval_key] = _eval_f1_subset(
                probe, fused_txt, labels_te_t, eval_label_idxs, device, args.batch_size
            )

            per_num["image"][train_key][eval_key] = {}
            per_num["text"][train_key][eval_key] = {}

            for count, idxs in sorted(groups_img.items()):
                idxs_arr = torch.as_tensor(idxs, dtype=torch.long)
                score = _eval_f1_subset(
                    probe,
                    fused_img[idxs_arr],
                    labels_te_i[idxs_arr],
                    eval_label_idxs,
                    device,
                    args.batch_size,
                )
                per_num["image"][train_key][eval_key][str(count)] = score

            for count, idxs in sorted(groups_txt.items()):
                idxs_arr = torch.as_tensor(idxs, dtype=torch.long)
                score = _eval_f1_subset(
                    probe,
                    fused_txt[idxs_arr],
                    labels_te_t[idxs_arr],
                    eval_label_idxs,
                    device,
                    args.batch_size,
                )
                per_num["text"][train_key][eval_key][str(count)] = score

    (args.output_dir / "l3o_random_attention_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    (args.output_dir / "l3o_random_attention_results_by_num.json").write_text(
        json.dumps(per_num, indent=2), encoding="utf-8"
    )

    # Simple plot of mean over tasks/nums (image/text averaged)
    def mean_scores(per_num_side: dict) -> float:
        vals = []
        for train_dict in per_num_side.values():
            for eval_dict in train_dict.values():
                for v in eval_dict.values():
                    vals.append(float(v))
        return float(np.mean(vals)) if vals else 0.0

    mean_img = mean_scores(per_num["image"])
    mean_txt = mean_scores(per_num["text"])
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.bar(["image", "text"], [mean_img, mean_txt], color=["#4C9AFF", "#FFB347"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 (mean over tasks/num_corruptions)")
    ax.set_title("Random attention baseline")
    fig.tight_layout()
    plot_path = args.output_dir / f"{args.run_name}_summary.png"
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)
    print(f"Wrote {plot_path}")


if __name__ == "__main__":
    main()
