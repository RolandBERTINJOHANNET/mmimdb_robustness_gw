#!/usr/bin/env bash
set -euo pipefail

# Multi-seed runner for L3O attention, DynMM, and GMU.
# Hardcoded defaults for reproducibility. Environment overrides are ignored for EMB_DIR to avoid stale paths.
SEEDS=${SEEDS:-"0 1 2"}
DEVICE=${DEVICE:-cuda}
OUT_ROOT=${OUT_ROOT:-l3o_runs}
ATT_CKPT=${ATT_CKPT:-"./checkpoints/gw/last.ckpt"}
GW_CKPT=${GW_CKPT:-"./checkpoints/gw/last.ckpt"}
EMB_DIR=${EMB_DIR:-"./embeddings/corrupted_embeddings"}

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ATT_SCRIPT="${SCRIPTS_DIR}/train_attention_probe_l3o.py"
DYN_SCRIPT="${SCRIPTS_DIR}/train_dynmm_l3o.py"
GMU_SCRIPT="${SCRIPTS_DIR}/train_gmu_l3o.py"

mkdir -p "${OUT_ROOT}"

run_one() {
  local seed="$1"
  echo "[Seed ${seed}] attention" >&2
  python "${ATT_SCRIPT}" \
    --ckpt "${ATT_CKPT}" \
    --output-dir "${OUT_ROOT}/attention_s${seed}" \
    --device "${DEVICE}" \
    --seed "${seed}" \
    --run-name "l3o_attention_s${seed}" \
    ${EMB_DIR:+--emb-dir "${EMB_DIR}"}

  echo "[Seed ${seed}] dynmm" >&2
  python "${DYN_SCRIPT}" \
    --gw-ckpt "${GW_CKPT}" \
    --output-dir "${OUT_ROOT}/dynmm_s${seed}" \
    --device "${DEVICE}" \
    --seed "${seed}" \
    --run-name "l3o_dynmm_s${seed}" \
    ${EMB_DIR:+--emb-dir "${EMB_DIR}"}

  echo "[Seed ${seed}] gmu" >&2
  python "${GMU_SCRIPT}" \
    --gw-ckpt "${GW_CKPT}" \
    --output-dir "${OUT_ROOT}/gmu_s${seed}" \
    --device "${DEVICE}" \
    --seed "${seed}" \
    --run-name "l3o_gmu_s${seed}" \
    ${EMB_DIR:+--emb-dir "${EMB_DIR}"}
}

for seed in ${SEEDS}; do
  run_one "${seed}"
done

# Aggregate means/stds across seeds.
python - <<'PY'
import json
from pathlib import Path
import statistics
import sys

seeds = "${SEEDS}".split()
root = Path("${OUT_ROOT}")
if not seeds:
    sys.exit("No seeds provided")

methods = {
    "attention": {
        "subdir": "attention_s{seed}",
        "files": ["l3o_attention_results.json", "l3o_attention_results_by_num.json"],
    },
    "dynmm": {
        "subdir": "dynmm_s{seed}",
        "files": ["l3o_dynmm_results.json", "l3o_dynmm_results_by_num.json"],
    },
    "gmu": {
        "subdir": "gmu_s{seed}",
        "files": ["l3o_gmu_results.json", "l3o_gmu_results_by_num.json"],
    },
}

agg_dir = root / "aggregated"
agg_dir.mkdir(parents=True, exist_ok=True)


def agg_dict(dicts):
    # Recursive mean/std over matching keys.
    if not dicts:
        return {}
    if isinstance(dicts[0], dict):
        keys = set(dicts[0].keys())
        for d in dicts[1:]:
            keys &= set(d.keys())
        return {k: agg_dict([d[k] for d in dicts if k in d]) for k in keys}
    # assume numeric leaf
    vals = [float(x) for x in dicts]
    mean = sum(vals) / len(vals)
    std = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    return {"mean": mean, "std": std}


def load_jsons(method, rel_path):
    out = []
    for seed in seeds:
        path = root / methods[method]["subdir"].format(seed=seed) / rel_path
        if path.exists():
            out.append(json.loads(path.read_text()))
    return out

for method, cfg in methods.items():
    for rel in cfg["files"]:
        dicts = load_jsons(method, rel)
        if not dicts:
            continue
        agg = agg_dict(dicts)
        out_path = agg_dir / f"{rel.replace('.json','')}_agg.json"
        out_path.write_text(json.dumps(agg, indent=2), encoding="utf-8")
        print(f"Wrote {out_path}")
PY
