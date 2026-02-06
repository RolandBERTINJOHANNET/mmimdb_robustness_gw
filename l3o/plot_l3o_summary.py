#!/usr/bin/env python3
"""
Plot L3O summary barplot (in-dist vs out-of-dist) for:
  - Ours (learned attention)
  - DynMM
  - GMU
  - Ours (random attention)

Expected inputs (per-num JSONs):
  - l3o_outputs/l4o_attention_results_by_num.json
  - l3o_dynmm_outputs/l4o_dynmm_results_by_num.json
  - l3o_gmu_outputs/l4o_gmu_results_by_num.json
  - l3o_random_outputs/l3o_random_attention_results_by_num.json
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def mean_side(entries: dict) -> float:
    vals = []
    for train_dict in entries.values():
        for eval_dict in train_dict.values():
            for v in eval_dict.values():
                vals.append(float(v))
    return float(np.mean(vals)) if vals else 0.0


def in_out_split(entries: dict) -> tuple[float, float]:
    """Return (in_dist, out_dist) means. in_dist = train_task == eval_task."""
    in_vals, out_vals = [], []
    for train_key, eval_dict in entries.items():
        t_idx = int(train_key.split("_")[-1])
        for eval_key, num_dict in eval_dict.items():
            e_idx = int(eval_key.split("_")[-1])
            for v in num_dict.values():
                (in_vals if t_idx == e_idx else out_vals).append(float(v))
    in_mean = float(np.mean(in_vals)) if in_vals else 0.0
    out_mean = float(np.mean(out_vals)) if out_vals else 0.0
    return in_mean, out_mean


def aggregate(path: Path) -> dict:
    data = load(path)
    in_img, out_img = in_out_split(data["image"])
    in_txt, out_txt = in_out_split(data["text"])
    return {
        "in": (in_img + in_txt) / 2.0,
        "out": (out_img + out_txt) / 2.0,
        "in_img": in_img,
        "out_img": out_img,
        "in_txt": in_txt,
        "out_txt": out_txt,
    }


def main() -> None:
    # Prefer per-seed runs filtered to corruption=4 under l3o_runs; fall back to top-level outputs if needed.
    inputs = [
        ("Ours (learned)", Path("l3o_runs/attention_s0/l3o_attention_results_by_num.json"), "#4daf4a"),
        ("Ours (random)", Path("l3o_random_outputs/l3o_random_attention_results_by_num.json"), "#4daf4a"),  # hatch
        ("DynMM", Path("l3o_runs/dynmm_s0/l3o_dynmm_results_by_num.json"), "#e41a1c"),
        ("GMU", Path("l3o_runs/gmu_s0/l3o_gmu_results_by_num.json"), "#377eb8"),
    ]

    rows = []
    for label, path, color in inputs:
        if not path.exists():
            # fallback to top-level outputs if per-seed missing
            fallback_map = {
                "Ours (learned)": Path("l3o_outputs/l4o_attention_results_by_num.json"),
                "Ours (random)": Path("l3o_random_outputs/l3o_random_attention_results_by_num.json"),
                "DynMM": Path("l3o_dynmm_outputs/l4o_dynmm_results_by_num.json"),
                "GMU": Path("l3o_gmu_outputs/l4o_gmu_results_by_num.json"),
            }
            path = fallback_map[label]
            if not path.exists():
                raise SystemExit(f"Missing required input: {path}")
        agg = aggregate(path)
        # Keep only corruption level 4
        # aggregate already averages over all counts; instead recompute for count=4 only
        data = load(path)
        def in_out_for_count(data, count_str):
            in_vals, out_vals = [], []
            for train_key, eval_dict in data["image"].items():
                t_idx = int(train_key.split("_")[-1])
                for eval_key, num_dict in eval_dict.items():
                    e_idx = int(eval_key.split("_")[-1])
                    if count_str in num_dict:
                        v_img = num_dict[count_str]
                        if t_idx == e_idx:
                            in_vals.append(v_img)
                        else:
                            out_vals.append(v_img)
            for train_key, eval_dict in data["text"].items():
                t_idx = int(train_key.split("_")[-1])
                for eval_key, num_dict in eval_dict.items():
                    e_idx = int(eval_key.split("_")[-1])
                    if count_str in num_dict:
                        v_txt = num_dict[count_str]
                        if t_idx == e_idx:
                            in_vals.append(v_txt)
                        else:
                            out_vals.append(v_txt)
            in_mean = float(np.mean(in_vals)) if in_vals else 0.0
            out_mean = float(np.mean(out_vals)) if out_vals else 0.0
            return in_mean, out_mean

        in_mean, out_mean = in_out_for_count(data, "4")
        rows.append((label, {"in": in_mean, "out": out_mean}, color))

    labels = [r[0] for r in rows]
    colors = [r[2] for r in rows]
    in_vals = [r[1]["in"] for r in rows]
    out_vals = [r[1]["out"] for r in rows]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 4))
    bars_in = ax.bar(x - width / 2, in_vals, width, label="in-dist", color=colors)
    bars_out = ax.bar(x + width / 2, out_vals, width, label="out-of-dist", color=colors, alpha=0.7)
    # Apply hatch to the random bar(s)
    for idx, label in enumerate(labels):
        if "random" in label.lower():
            bars_in[idx].set_hatch("//")
            bars_out[idx].set_hatch("//")

    ax.set_xticks(x, labels, rotation=0)
    y_max = max(max(in_vals), max(out_vals), 0.0)
    ax.set_ylim(0, y_max + 0.05)
    ax.set_ylabel("Macro-F1 (mean of image/text)")
    ax.set_title("")
    fig.tight_layout()
    out_path = Path("plots/l3o_method_summary_barplot.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
