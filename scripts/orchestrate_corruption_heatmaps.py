#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Dict, List

import matplotlib.pyplot as plt
import numpy as np

from gmu import train_gmu_corrupted
from train_attention_probe_corrupted import train_attention_probe_corrupted
from train_dynmm_probe_corrupted import train_dynmm_corrupted


def _parse_int_list(value: str) -> list[int]:
    return [int(v.strip()) for v in value.split(",") if v.strip()]


def _avg_side_metric(per_num: dict, count: int, metric_key: str) -> float:
    vals: list[float] = []
    for side in ("image", "text"):
        entry = per_num.get(side, {}).get(str(count), {})
        val = entry.get(metric_key)
        if val is None:
            continue
        if isinstance(val, float) and np.isnan(val):
            continue
        vals.append(float(val))
    if not vals:
        return float("nan")
    return float(np.mean(vals))


def _plot_heatmaps(
    heatmaps: Dict[str, np.ndarray],
    *,
    train_counts: list[int],
    eval_counts: list[int],
    title: str,
    output_path: Path,
) -> None:
    values = np.concatenate([m.ravel() for m in heatmaps.values() if m.size > 0])
    values = values[~np.isnan(values)]
    if values.size:
        vmin = float(values.min())
        vmax = float(values.max())
    else:
        vmin, vmax = 0.0, 1.0
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharex=True, sharey=True)
    methods = ["gmu", "dynmm", "attention"]
    for ax, method in zip(axes, methods):
        mat = heatmaps[method]
        masked = np.ma.masked_invalid(mat)
        cmap = plt.cm.viridis.copy()
        cmap.set_bad(color="#DDDDDD")
        im = ax.imshow(masked, origin="lower", vmin=vmin, vmax=vmax, cmap=cmap, aspect="auto")
        ax.set_title(method)
        ax.set_xticks(range(len(eval_counts)), [str(c) for c in eval_counts])
        ax.set_yticks(range(len(train_counts)), [str(c) for c in train_counts])
        ax.set_xlabel("eval num_corruptions")
        if ax is axes[0]:
            ax.set_ylabel("train num_corruptions")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _run_method(
    method_name: str,
    train_fn: Callable[..., dict],
    metric_key: str,
    *,
    train_counts: list[int],
    eval_counts: list[int],
    seed: int,
    output_root: Path,
    base_kwargs: dict,
) -> tuple[np.ndarray, dict]:
    heatmap = np.full((len(train_counts), len(eval_counts)), np.nan, dtype=np.float64)
    raw: dict[str, dict] = {}
    for ti, train_num in enumerate(train_counts):
        out_dir = output_root / method_name / f"seed_{seed}" / f"train_{train_num}"
        result = train_fn(
            output_dir=out_dir,
            seed=seed,
            train_num_corruptions=train_num,
            eval_counts=eval_counts,
            eval_splits=("test",),
            write_outputs=False,
            **base_kwargs,
        )
        per_num = result["split_results"]["test"]["per_num"]
        raw[str(train_num)] = per_num
        for ei, eval_num in enumerate(eval_counts):
            heatmap[ti, ei] = _avg_side_metric(per_num, eval_num, metric_key)
    return heatmap, raw


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--emb-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument(
        "--avg-seeds",
        type=str,
        default=None,
        help="Comma-separated seeds to average (default: all seeds).",
    )
    args = parser.parse_args()

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = _parse_int_list(args.seeds)
    if not seeds:
        raise RuntimeError("No seeds provided.")
    avg_seeds = _parse_int_list(args.avg_seeds) if args.avg_seeds else seeds
    for s in avg_seeds:
        if s not in seeds:
            raise RuntimeError(f"avg-seed {s} not in seeds list.")

    train_counts = [0, 1, 2, 3, 4]
    eval_counts = [0, 1, 2, 3, 4]

    methods = {
        "gmu": {
            "fn": train_gmu_corrupted,
            "metric_key": "gmu_f1",
            "base_kwargs": {"emb_dir": args.emb_dir, "device": args.device},
        },
        "dynmm": {
            "fn": train_dynmm_corrupted,
            "metric_key": "dynmm_f1",
            "base_kwargs": {"emb_dir": args.emb_dir, "device": args.device},
        },
        "attention": {
            "fn": train_attention_probe_corrupted,
            "metric_key": "attention_f1",
            "base_kwargs": {
                "dataset_dir": args.dataset_dir,
                "emb_dir": args.emb_dir,
                "device": args.device,
            },
        },
    }

    results: dict[str, dict] = {}
    heatmaps: dict[str, dict[str, list[list[float]]]] = {}

    for seed in seeds:
        seed_key = str(seed)
        results[seed_key] = {}
        heatmaps[seed_key] = {}
        for method_name, cfg in methods.items():
            heatmap, raw = _run_method(
                method_name,
                cfg["fn"],
                cfg["metric_key"],
                train_counts=train_counts,
                eval_counts=eval_counts,
                seed=seed,
                output_root=output_dir,
                base_kwargs=cfg["base_kwargs"],
            )
            results[seed_key][method_name] = raw
            heatmaps[seed_key][method_name] = heatmap.tolist()

    avg_heatmaps: dict[str, list[list[float]]] = {}
    for method_name in methods:
        mats = [np.array(heatmaps[str(s)][method_name], dtype=np.float64) for s in avg_seeds]
        avg_mat = np.nanmean(np.stack(mats, axis=0), axis=0)
        avg_heatmaps[method_name] = avg_mat.tolist()

    plot_path = output_dir / f"heatmaps_avg_seeds_{'-'.join(str(s) for s in avg_seeds)}.png"
    plot_mats = {m: np.array(avg_heatmaps[m]) for m in methods}
    _plot_heatmaps(
        plot_mats,
        train_counts=train_counts,
        eval_counts=eval_counts,
        title=f"avg heatmaps (seeds={avg_seeds})",
        output_path=plot_path,
    )

    out_json = {
        "config": {
            "train_counts": train_counts,
            "eval_counts": eval_counts,
            "seeds": seeds,
            "avg_seeds": avg_seeds,
            "methods": {k: v["metric_key"] for k, v in methods.items()},
        },
        "results": results,
        "heatmaps": heatmaps,
        "avg_heatmaps": avg_heatmaps,
    }
    json_path = output_dir / "corruption_heatmaps.json"
    json_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
