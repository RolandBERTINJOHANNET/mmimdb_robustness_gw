#!/usr/bin/env python3
"""
One-shot orchestrator for L3O experiments.

Runs attention, DynMM, and GMU L3O training/eval for one or more seeds,
writing outputs into a structured directory tree:

  <output_dir>/<method>/seed_<seed>/

It simply forwards to the existing L3O runners:
- scripts/l3o/train_attention_probe_l3o.py
- scripts/l3o/train_dynmm_l3o.py
- scripts/l3o/train_gmu_l3o.py

Paper-fidelity defaults are preserved; only paths/seeds/output-dir/ckpt/device
are managed here.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[1]
L3O_DIR = REPO_ROOT / "l3o"


def _parse_seeds(s: str) -> List[int]:
    if not s:
        return [0]
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _run(cmd: list[str]) -> None:
    print(f"[run] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to GW checkpoint (.ckpt)")
    parser.add_argument("--emb-dir", type=Path, default=None, help="Embeddings directory override (optional)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Root output directory for all methods")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--seeds",
        type=str,
        default="0,1,2",
        help="Comma-separated list of seeds (default: 0,1,2)",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="attention,dynmm,gmu",
        help="Comma-separated subset of methods to run",
    )
    args = parser.parse_args()

    seeds = _parse_seeds(args.seeds)
    methods = {m.strip().lower() for m in args.methods.split(",") if m.strip()}
    allowed = {"attention", "dynmm", "gmu"}
    unknown = methods - allowed
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}")
    if not methods:
        raise ValueError("No methods selected.")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        seed_tag = f"seed_{seed}"

        if "attention" in methods:
            out_dir = args.output_dir / "attention" / seed_tag
            out_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable,
                str(L3O_DIR / "train_attention_probe_l3o.py"),
                "--ckpt",
                str(args.ckpt),
                "--output-dir",
                str(out_dir),
                "--device",
                args.device,
                "--seed",
                str(seed),
            ]
            if args.emb_dir:
                cmd += ["--emb-dir", str(args.emb_dir)]
            _run(cmd)

        if "dynmm" in methods:
            out_dir = args.output_dir / "dynmm" / seed_tag
            out_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable,
                str(L3O_DIR / "train_dynmm_l3o.py"),
                "--ckpt",
                str(args.ckpt),
                "--output-dir",
                str(out_dir),
                "--device",
                args.device,
                "--seed",
                str(seed),
            ]
            if args.emb_dir:
                cmd += ["--emb-dir", str(args.emb_dir)]
            _run(cmd)

        if "gmu" in methods:
            out_dir = args.output_dir / "gmu" / seed_tag
            out_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable,
                str(L3O_DIR / "train_gmu_l3o.py"),
                "--ckpt",
                str(args.ckpt),
                "--output-dir",
                str(out_dir),
                "--device",
                args.device,
                "--seed",
                str(seed),
            ]
            if args.emb_dir:
                cmd += ["--emb-dir", str(args.emb_dir)]
            _run(cmd)


if __name__ == "__main__":
    main()
