#!/usr/bin/env python3
"""
Train learned attention (init_learned_attention) on corrupted variants only,
with GW + MLP probe frozen. Compares to FixedShared baseline.
Defaults are centralized in training_defaults.py as the canonical attention recipe.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchmetrics.classification import F1Score
import matplotlib.pyplot as plt

from shimmer.modules.selection import FixedSharedSelection, RandomSelection, SelectionBase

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
    DEFAULT_ATTENTION_ATTN_EPOCHS,
    DEFAULT_ATTENTION_ATTN_HEAD_SIZE,
    DEFAULT_ATTENTION_ATTN_LR,
    DEFAULT_ATTENTION_ATTN_WEIGHT_DECAY,
    DEFAULT_ATTENTION_BATCH_SIZE,
    DEFAULT_ATTENTION_NUM_CORRUPTIONS,
    DEFAULT_ATTENTION_RANDOM_TEMPERATURE,
    DEFAULT_ATTENTION_SAMPLE_COUNT,
    DEFAULT_ATTENTION_TARGET_SEVERITY,
)
from probe_gw_latents import (
    build_model,
    build_label_map,
    group_indices_by_method,
    load_embeddings,
    make_label_matrix,
)
from probe_mlp import train_mlp_probe

TARGET_SEVERITY = DEFAULT_ATTENTION_TARGET_SEVERITY
SAMPLE_COUNT = DEFAULT_ATTENTION_SAMPLE_COUNT


def fuse_latents(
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


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class AlwaysSelectSelection(SelectionBase):
    """Deterministic selection that always chooses a single domain."""

    def __init__(self, domain: str) -> None:
        super().__init__()
        self.domain = domain

    def forward(self, domains, encodings_pre_fusion):  # type: ignore[override]
        first = next(iter(domains.values()))
        bs = first.shape[0]
        device = first.device
        out = {}
        for name in domains:
            out[name] = torch.ones(bs, device=device) if name == self.domain else torch.zeros(bs, device=device)
        return out


def make_loader(feats: torch.Tensor, labels: torch.Tensor, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(feats, labels)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def filter_severity(
    img: np.ndarray,
    txt: np.ndarray,
    rows: list[dict],
    *,
    severity: int,
    severity_key: str,
    label: str,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    idxs = [i for i, r in enumerate(rows) if r.get(severity_key) == severity]
    if not idxs:
        raise RuntimeError(f"No rows with severity={severity} for {label}.")
    idxs_arr = np.asarray(idxs, dtype=np.int64)
    rows_out = [rows[i] for i in idxs]
    return img[idxs_arr], txt[idxs_arr], rows_out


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


def summarize_rows(rows: list[dict], method_key: str, severity_key: str, *, label: str) -> None:
    sev = Counter(r.get(severity_key) for r in rows)
    methods = Counter()
    none_count = 0
    for r in rows:
        method = r.get(method_key)
        if method is None:
            none_count += 1
            continue
        if isinstance(method, (list, tuple)):
            for m in set(method):
                if m is None:
                    continue
                methods[m] += 1
        else:
            methods[method] += 1
    method_counts = {k: v for k, v in sorted(methods.items()) if k is not None}
    print(
        f"[{label}] rows={len(rows)} severity={dict(sorted(sev.items()))} "
        f"methods={method_counts} none_method={none_count}"
    )
    if not rows:
        return
    if len(rows) <= SAMPLE_COUNT:
        idxs = list(range(len(rows)))
    else:
        idxs = np.linspace(0, len(rows) - 1, num=SAMPLE_COUNT, dtype=int).tolist()
    for i in idxs:
        r = rows[i]
        print(
            f"[{label}] side_severity={r.get(severity_key)} "
            f"image_severity={r.get('image_severity')} text_severity={r.get('text_severity')} "
            f"method={r.get(method_key)} stem={r.get('stem')}"
        )


def extract_severities(rows: list[dict]) -> list[dict]:
    return [
        {
            "image_severity": r.get("image_severity"),
            "text_severity": r.get("text_severity"),
        }
        for r in rows
    ]


def _num_corruptions_for_rows(rows: list[dict], side: str) -> list[int | None]:
    cache: dict[str, dict] = {}
    out: list[int | None] = []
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


def eval_probe(
    probe: nn.Module,
    feats: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> float:
    num_labels = labels.shape[1]
    f1 = F1Score(task="multilabel", num_labels=num_labels, average="macro").to(device)
    loader = make_loader(feats, labels, batch_size=batch_size, shuffle=False)
    probe.eval()
    with torch.inference_mode():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            preds = (torch.sigmoid(probe(xb)) > 0.5).to(torch.int64)
            f1.update(preds, yb.to(torch.int64))
    return float(f1.compute().cpu().item())


def train_attention_probe_corrupted(
    *,
    dataset_dir: Path,
    emb_dir: Path,
    output_dir: Path,
    ckpt: Path = DEFAULT_GW_CKPT,
    device: str = "cuda",
    batch_size: int = DEFAULT_ATTENTION_BATCH_SIZE,
    probe_epochs: int = DEFAULT_PROBE_EPOCHS,
    probe_lr: float = DEFAULT_PROBE_LR,
    probe_weight_decay: float = DEFAULT_PROBE_WEIGHT_DECAY,
    probe_hidden_dims: str | list[int] = ",".join(str(x) for x in DEFAULT_PROBE_HIDDEN_DIMS),
    probe_dropout: float = DEFAULT_PROBE_DROPOUT,
    probe_activation: str = DEFAULT_PROBE_ACTIVATION,
    probe_batch_size: int = DEFAULT_PROBE_BATCH_SIZE,
    attn_epochs: int = DEFAULT_ATTENTION_ATTN_EPOCHS,
    attn_lr: float = DEFAULT_ATTENTION_ATTN_LR,
    attn_weight_decay: float = DEFAULT_ATTENTION_ATTN_WEIGHT_DECAY,
    attn_head_size: int = DEFAULT_ATTENTION_ATTN_HEAD_SIZE,
    random_temperature: float = DEFAULT_ATTENTION_RANDOM_TEMPERATURE,
    train_num_corruptions: int | None = None,
    seed: int | None = None,
    eval_counts: list[int] | None = None,
    eval_splits: tuple[str, ...] = ("train", "val", "test"),
    write_outputs: bool = True,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    if seed is not None:
        _set_seed(seed)
    torch_device = torch.device(device if torch.cuda.is_available() else "cpu")

    # Load clean embeddings for probe training
    img_tr, txt_tr, rows_tr = load_embeddings(emb_dir, "train", {"clean"})
    img_va, txt_va, rows_va = load_embeddings(emb_dir, "val", {"clean"})
    img_te, txt_te, rows_te = load_embeddings(emb_dir, "test", {"clean"})

    label_map = build_label_map(rows_tr)
    labels_tr = torch.from_numpy(make_label_matrix(rows_tr, label_map))
    labels_va = torch.from_numpy(make_label_matrix(rows_va, label_map))
    labels_te = torch.from_numpy(make_label_matrix(rows_te, label_map))

    if write_outputs:
        with (output_dir / "label_map_clean.json").open("w") as f:
            json.dump(label_map, f, indent=2)

    # Load GW model
    model = build_model(ckpt, img_tr.shape[1], txt_tr.shape[1]).to(torch_device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Fused latents (clean) using RandomSelection for probe training
    random_sel = RandomSelection(temperature=random_temperature).to(torch_device)
    fused_tr = fuse_latents(model, img_tr, txt_tr, random_sel, torch_device, batch_size)
    fused_va = fuse_latents(model, img_va, txt_va, random_sel, torch_device, batch_size)
    fused_te = fuse_latents(model, img_te, txt_te, random_sel, torch_device, batch_size)

    # FixedShared baseline still used for comparison later.
    fixed_sel = FixedSharedSelection().to(torch_device)
    oracle_text = AlwaysSelectSelection("caption_embeddings").to(torch_device)
    oracle_image = AlwaysSelectSelection("image_latents").to(torch_device)

    # Train MLP probe on clean fused latents (RandomSelection fusion).
    feats_tr = fused_tr.to(torch.float32)
    feats_va = fused_va.to(torch.float32)
    feats_te = fused_te.to(torch.float32)
    if isinstance(probe_hidden_dims, str):
        hidden_dims = parse_hidden_dims(probe_hidden_dims)
    else:
        hidden_dims = list(probe_hidden_dims)
    probe, _ = train_mlp_probe(
        feats_tr,
        labels_tr.to(torch.float32),
        feats_va,
        labels_va.to(torch.float32),
        hidden_dims=hidden_dims,
        dropout=probe_dropout,
        activation=probe_activation,
        epochs=probe_epochs,
        lr=probe_lr,
        weight_decay=probe_weight_decay,
        batch_size=probe_batch_size,
        device=torch_device,
    )
    for p in probe.parameters():
        p.requires_grad_(False)
    probe.eval()

    # Load corrupted splits (image + text variants)
    split_data = {}
    for split in ("train", "val", "test"):
        img_i, txt_i, rows_i = load_embeddings(emb_dir, split, {"image"})
        img_t, txt_t, rows_t = load_embeddings(emb_dir, split, {"text"})
        img_i, txt_i, rows_i = filter_severity(
            img_i,
            txt_i,
            rows_i,
            severity=TARGET_SEVERITY,
            severity_key="image_severity",
            label=f"{split} image",
        )
        img_t, txt_t, rows_t = filter_severity(
            img_t,
            txt_t,
            rows_t,
            severity=TARGET_SEVERITY,
            severity_key="text_severity",
            label=f"{split} text",
        )
        split_data[split] = {
            "image": {"img": img_i, "txt": txt_i, "rows": rows_i},
            "text": {"img": img_t, "txt": txt_t, "rows": rows_t},
        }

    use_clean_train = train_num_corruptions == 0
    if not use_clean_train and train_num_corruptions is not None:
        img_tr_i = split_data["train"]["image"]["img"]
        txt_tr_i = split_data["train"]["image"]["txt"]
        rows_tr_i = split_data["train"]["image"]["rows"]
        img_tr_t = split_data["train"]["text"]["img"]
        txt_tr_t = split_data["train"]["text"]["txt"]
        rows_tr_t = split_data["train"]["text"]["rows"]
        img_tr_i, txt_tr_i, rows_tr_i = filter_num_corruptions(
            img_tr_i,
            txt_tr_i,
            rows_tr_i,
            num_corruptions=train_num_corruptions,
            side="image",
            label="train image",
        )
        img_tr_t, txt_tr_t, rows_tr_t = filter_num_corruptions(
            img_tr_t,
            txt_tr_t,
            rows_tr_t,
            num_corruptions=train_num_corruptions,
            side="text",
            label="train text",
        )
        split_data["train"]["image"] = {"img": img_tr_i, "txt": txt_tr_i, "rows": rows_tr_i}
        split_data["train"]["text"] = {"img": img_tr_t, "txt": txt_tr_t, "rows": rows_tr_t}

    if use_clean_train:
        img_tr_c = img_tr
        txt_tr_c = txt_tr
        rows_tr_c = rows_tr
    else:
        img_tr_i = split_data["train"]["image"]["img"]
        txt_tr_i = split_data["train"]["image"]["txt"]
        rows_tr_i = split_data["train"]["image"]["rows"]
        img_tr_t = split_data["train"]["text"]["img"]
        txt_tr_t = split_data["train"]["text"]["txt"]
        rows_tr_t = split_data["train"]["text"]["rows"]
        img_tr_c = np.concatenate([img_tr_i, img_tr_t], axis=0)
        txt_tr_c = np.concatenate([txt_tr_i, txt_tr_t], axis=0)
        rows_tr_c = rows_tr_i + rows_tr_t
    labels_tr_c = torch.from_numpy(make_label_matrix(rows_tr_c, label_map))

    # Learned attention (trainable)
    learned_sel = model.init_learned_attention(head_size=attn_head_size)
    learned_sel.to(torch_device)
    for p in learned_sel.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(learned_sel.parameters(), lr=attn_lr, weight_decay=attn_weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(img_tr_c), torch.from_numpy(txt_tr_c), labels_tr_c),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )

    for _ in range(attn_epochs):
        for xb_img, xb_txt, yb in train_loader:
            xb_img = xb_img.to(torch_device)
            xb_txt = xb_txt.to(torch_device)
            yb = yb.to(torch_device)
            opt.zero_grad(set_to_none=True)
            fused = model.gw_mod.encode_and_fuse(
                {"image_latents": xb_img, "caption_embeddings": xb_txt}, learned_sel
            )
            logits = probe(fused)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

    attn_payload = {
        "config": {
            "head_size": attn_head_size,
            "per_domain_keys": False,
            "stopgrad": True,
            "key_on_prefusion": True,
        },
        "state_dict": learned_sel.state_dict(),
    }
    attn_path = output_dir / f"learned_attention_{ckpt.parent.name}.pt"
    if write_outputs:
        torch.save(attn_payload, attn_path)

    counts = eval_counts
    if counts is None:
        counts = [1, 2, 3, 4]

    rows_tr_i = split_data["train"]["image"]["rows"]
    rows_tr_t = split_data["train"]["text"]["rows"]
    do_not_use = {
        "train_image": extract_severities(rows_tr_i),
        "train_text": extract_severities(rows_tr_t),
    }

    clean_by_split = {
        "train": {"img": img_tr, "txt": txt_tr, "labels": labels_tr},
        "val": {"img": img_va, "txt": txt_va, "labels": labels_va},
        "test": {"img": img_te, "txt": txt_te, "labels": labels_te},
    }

    split_results: dict[str, dict] = {}
    for split in eval_splits:
        results = {}
        per_method = {}
        per_num = {}
        clean_fixed = None
        clean_attn = None
        if 0 in counts:
            clean_fixed = fuse_latents(
                model,
                clean_by_split[split]["img"],
                clean_by_split[split]["txt"],
                fixed_sel,
                torch_device,
                batch_size,
            )
            clean_attn = fuse_latents(
                model,
                clean_by_split[split]["img"],
                clean_by_split[split]["txt"],
                learned_sel,
                torch_device,
                batch_size,
            )

        for side in ["image", "text"]:
            severity_key = "image_severity" if side == "image" else "text_severity"
            img_c = split_data[split][side]["img"]
            txt_c = split_data[split][side]["txt"]
            rows_c = split_data[split][side]["rows"]
            method_key = "image_method" if side == "image" else "text_method"
            if split == "test":
                summarize_rows(
                    rows_c,
                    method_key,
                    severity_key,
                    label=f"{split} {side} ({severity_key}={TARGET_SEVERITY})",
                )
            if split == "test":
                do_not_use[f"{split}_{side}"] = extract_severities(rows_c)

            labels_c = torch.from_numpy(make_label_matrix(rows_c, label_map))

            fused_fixed = fuse_latents(model, img_c, txt_c, fixed_sel, torch_device, batch_size)
            fused_attn = fuse_latents(model, img_c, txt_c, learned_sel, torch_device, batch_size)
            oracle_sel = oracle_text if side == "image" else oracle_image
            fused_oracle = fuse_latents(model, img_c, txt_c, oracle_sel, torch_device, batch_size)

            f1_fixed = eval_probe(probe, fused_fixed, labels_c, torch_device, probe_batch_size)
            f1_attn = eval_probe(probe, fused_attn, labels_c, torch_device, probe_batch_size)

            results[side] = {"fixedshared_f1": f1_fixed, "attention_f1": f1_attn}

            num_corrs = _num_corruptions_for_rows(rows_c, side)
            per_num_scores = {}
            for count in counts:
                if count == 0:
                    labels_clean = clean_by_split[split]["labels"]
                    if clean_fixed is None or clean_attn is None:
                        raise RuntimeError("Expected clean fused features for count=0 evaluation.")
                    oracle_sel_clean = oracle_text if side == "image" else oracle_image
                    fused_oracle_clean = fuse_latents(
                        model,
                        clean_by_split[split]["img"],
                        clean_by_split[split]["txt"],
                        oracle_sel_clean,
                        torch_device,
                        batch_size,
                    )
                    f_fixed = eval_probe(
                        probe, clean_fixed, labels_clean, torch_device, probe_batch_size
                    )
                    f_attn = eval_probe(
                        probe, clean_attn, labels_clean, torch_device, probe_batch_size
                    )
                    f_oracle = eval_probe(
                        probe, fused_oracle_clean, labels_clean, torch_device, probe_batch_size
                    )
                    per_num_scores[str(count)] = {
                        "count": int(labels_clean.shape[0]),
                        "fixedshared_f1": f_fixed,
                        "attention_f1": f_attn,
                        "oracle_f1": f_oracle,
                    }
                    continue

                idxs = [i for i, n in enumerate(num_corrs) if n == count]
                if not idxs:
                    per_num_scores[str(count)] = {
                        "count": 0,
                        "fixedshared_f1": float("nan"),
                        "attention_f1": float("nan"),
                        "oracle_f1": float("nan"),
                    }
                    continue
                idxs_t = torch.as_tensor(idxs, dtype=torch.long)
                f_fixed = eval_probe(
                    probe, fused_fixed[idxs_t], labels_c[idxs_t], torch_device, probe_batch_size
                )
                f_attn = eval_probe(
                    probe, fused_attn[idxs_t], labels_c[idxs_t], torch_device, probe_batch_size
                )
                f_oracle = eval_probe(
                    probe, fused_oracle[idxs_t], labels_c[idxs_t], torch_device, probe_batch_size
                )
                per_num_scores[str(count)] = {
                    "count": int(len(idxs)),
                    "fixedshared_f1": f_fixed,
                    "attention_f1": f_attn,
                    "oracle_f1": f_oracle,
                }
            per_num[side] = per_num_scores

            groups = group_indices_by_method(rows_c, method_key)
            method_scores = {}
            for method, idxs in sorted(groups.items()):
                idxs_t = torch.as_tensor(idxs, dtype=torch.long)
                f_fixed = eval_probe(
                    probe, fused_fixed[idxs_t], labels_c[idxs_t], torch_device, probe_batch_size
                )
                f_attn = eval_probe(
                    probe, fused_attn[idxs_t], labels_c[idxs_t], torch_device, probe_batch_size
                )
                method_scores[method] = {
                    "fixedshared_f1": f_fixed,
                    "attention_f1": f_attn,
                }
            per_method[side] = method_scores

        split_results[split] = {
            "results": results,
            "per_num": per_num,
            "per_method": per_method,
        }

    clean_f1_fixed = eval_probe(probe, fused_te, labels_te, torch_device, probe_batch_size)

    if write_outputs:
        results = split_results.get("test", {}).get("results", {})
        per_num = split_results.get("test", {}).get("per_num", {})
        per_method = split_results.get("test", {}).get("per_method", {})
        with (output_dir / "attention_vs_fixedshared.json").open("w") as f:
            json.dump(results, f, indent=2)
        with (output_dir / "attention_vs_fixedshared_by_num.json").open("w") as f:
            json.dump(per_num, f, indent=2)
        with (output_dir / "attention_vs_fixedshared_per_method.json").open("w") as f:
            json.dump(per_method, f, indent=2)

        # Plot bars
        plot_dir = Path("plots")
        plot_dir.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(16, 5), sharey=True)
        plot_cfg = {
            "image": axes[0],
            "text": axes[1],
        }
        for side, ax in plot_cfg.items():
            num_scores = per_num.get(side, {})
            labels = [str(c) for c in counts]
            fixed_vals = [num_scores.get(str(c), {}).get("fixedshared_f1", float("nan")) for c in counts]
            attn_vals = [num_scores.get(str(c), {}).get("attention_f1", float("nan")) for c in counts]
            oracle_vals = [num_scores.get(str(c), {}).get("oracle_f1", float("nan")) for c in counts]
            x = np.arange(len(labels))
            width = 0.25
            ax.bar(x - width, fixed_vals, width, label="FixedShared", color="#FF7F0E")
            ax.bar(x, attn_vals, width, label="LearnedAttention", color="#1F77B4")
            ax.bar(x + width, oracle_vals, width, label="OracleClean", color="#2CA02C")
            ax.axhline(clean_f1_fixed, color="#2CA02C", linestyle="-", linewidth=1.5, label="clean")
            ax.set_xticks(x, labels, rotation=0)
            ax.set_title(f"{side} corruption (test, severity={TARGET_SEVERITY})")
            ax.set_ylabel("F1 mean" if side == "image" else "")
            ax.legend(loc="lower right")

        fig.tight_layout()
        plot_path = plot_dir / f"probe_attention_corruption_breakdown_{ckpt.parent.name}.png"
        fig.savefig(plot_path, dpi=200)
        plt.close(fig)

        do_not_use_path = output_dir / "do_not_use.json"
        do_not_use_path.write_text(json.dumps(do_not_use, indent=2), encoding="utf-8")

        print(json.dumps(split_results.get("test", {}).get("results", {}), indent=2))
        print(f"Wrote {output_dir / 'attention_vs_fixedshared.json'}")
        print(f"Wrote {output_dir / 'attention_vs_fixedshared_by_num.json'}")
        print(f"Wrote {output_dir / 'attention_vs_fixedshared_per_method.json'}")
        print(f"Wrote {do_not_use_path}")
        print(f"Wrote {attn_path}")
        print(f"Wrote {plot_path}")

    return {
        "split_results": split_results,
        "clean_f1_fixed": clean_f1_fixed,
        "train_num_corruptions": train_num_corruptions,
        "seed": seed,
        "attn_path": str(attn_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--emb-dir", type=Path, required=True)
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
    parser.add_argument("--attn-epochs", type=int, default=DEFAULT_ATTENTION_ATTN_EPOCHS)
    parser.add_argument("--attn-lr", type=float, default=DEFAULT_ATTENTION_ATTN_LR)
    parser.add_argument("--attn-weight-decay", type=float, default=DEFAULT_ATTENTION_ATTN_WEIGHT_DECAY)
    parser.add_argument("--attn-head-size", type=int, default=DEFAULT_ATTENTION_ATTN_HEAD_SIZE)
    parser.add_argument("--random-temperature", type=float, default=DEFAULT_ATTENTION_RANDOM_TEMPERATURE)
    parser.add_argument(
        "--num-corruptions",
        type=int,
        default=DEFAULT_ATTENTION_NUM_CORRUPTIONS,
        choices=[1, 2, 3, 4],
    )
    parser.add_argument(
        "--train-num-corruptions",
        type=int,
        default=None,
        choices=[0, 1, 2, 3, 4],
        help="Filter train data to a specific num_corruptions; default uses all.",
    )
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    eval_counts = [args.num_corruptions] if args.num_corruptions is not None else [1, 2, 3, 4]
    train_attention_probe_corrupted(
        dataset_dir=args.dataset_dir,
        emb_dir=args.emb_dir,
        output_dir=args.output_dir,
        ckpt=args.ckpt,
        device=args.device,
        batch_size=args.batch_size,
        probe_epochs=args.probe_epochs,
        probe_lr=args.probe_lr,
        probe_weight_decay=args.probe_weight_decay,
        probe_hidden_dims=args.probe_hidden_dims,
        probe_dropout=args.probe_dropout,
        probe_activation=args.probe_activation,
        probe_batch_size=args.probe_batch_size,
        attn_epochs=args.attn_epochs,
        attn_lr=args.attn_lr,
        attn_weight_decay=args.attn_weight_decay,
        attn_head_size=args.attn_head_size,
        random_temperature=args.random_temperature,
        train_num_corruptions=args.train_num_corruptions,
        seed=args.seed,
        eval_counts=eval_counts,
        eval_splits=("test",),
        write_outputs=True,
    )


if __name__ == "__main__":
    main()
