# Workflow

This is the end-to-end path to reproduce the paper results with the vendored code.

## 1) Environment
- Python: 3.11.x
- Install: `poetry install` (network needed for shimmer git dep; MM_Robustness is already vendored)
- A CUDA-capable GPU is recommended; torch/cu12 wheels will be selected automatically.

## 2) Data
- Place MM-IMDb under `./data/mmimdb` with `dataset/` and `split.json` as in the official release.

## 3) Corrupt the dataset
```bash
poetry run python scripts/make_mmimdb_corrupted_dataset.py \
  --data-dir ./data/mmimdb \
  --out-dir ./data/mmimdb_corrupted
```

## 4) Embed with DINOv2 (images) + BGE (text)
```bash
poetry run python scripts/embed_corrupted_dataset.py \
  --dataset-dir ./data/mmimdb_corrupted \
  --output-dir ./embeddings/corrupted_embeddings
```

## 5) Train the Global Workspace (3-mod: image/text/labels)
```bash
poetry run python scripts/train_gw.py \
  --emb-dir ./embeddings/corrupted_embeddings \
  --ckpt-dir ./checkpoints/gw \
  --log-dir ./logs \
  --run-name gw_resmlp_ws512 \
  --device cuda
```
Note: this uses the DINOv2+BGE latent dims and trains for the paper settings (resmlp enc/dec, ws=512, nl=2, hd=512, do=0.5).

## 6) Corruption heatmaps (GMU, DynMM, Attention)
```bash
poetry run python scripts/orchestrate_corruption_heatmaps.py \
  --emb-dir ./embeddings/corrupted_embeddings \
  --dataset-dir ./embeddings/corrupted_embeddings \
  --ckpt ./checkpoints/gw/<best>.ckpt \
  --output-dir ./results/heatmaps \
  --device cuda
```
Outputs: JSONs + heatmap PNGs in `./results/heatmaps`.

## 7) L3O cross-task transfer (Attention, DynMM, GMU)
```bash
poetry run python scripts/orchestrate_l3o.py \
  --ckpt ./checkpoints/gw/<best>.ckpt \
  --output-dir ./results/l3o \
  --device cuda
```
Outputs: per-method JSONs/plots under `./results/l3o`.

## 8) Optional baselines
- Standalone GMU/DynMM (non-L3O) are already run by the heatmap orchestrator. You can run `train_gmu_l3o.py` / `train_dynmm_l3o.py` directly if you want custom seeds/tasks.

## 9) Cleanup & sharing
- Do not commit data/embeddings/checkpoints/logs; `.gitignore` already excludes them.
- Share the repo with `pyproject.toml` + `poetry.lock` so others can `poetry install` and run the same commands.
