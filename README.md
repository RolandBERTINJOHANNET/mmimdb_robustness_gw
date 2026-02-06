# MMIMDb_robust_gw

Reproducible release of the Global Workspace + learned attention robustness experiments on MM-IMDb (DINOv2 + BGE backbones), including GMU, DynMM, and L3O runs.

- License: MIT
- Python: 3.11.x
- Env: Poetry (in-project venv). `poetry install` fetches shimmer (git) and uses vendored MM_Robustness.
- Data: User provides MM-IMDb under `./data/mmimdb` (we do not ship the dataset).

## Quickstart
```bash
# from repo root
poetry install  # network needed for shimmer git dep; MM_Robustness is vendored
poetry run python scripts/make_mmimdb_corrupted_dataset.py --data-dir ./data/mmimdb --out-dir ./data/mmimdb_corrupted
poetry run python scripts/embed_corrupted_dataset.py --dataset-dir ./data/mmimdb_corrupted --output-dir ./embeddings/corrupted_embeddings
poetry run python scripts/train_gw.py --emb-dir ./embeddings/corrupted_embeddings --ckpt-dir ./checkpoints/gw --log-dir ./logs --run-name gw_resmlp_ws512 --device cuda
poetry run python scripts/orchestrate_corruption_heatmaps.py --emb-dir ./embeddings/corrupted_embeddings --dataset-dir ./embeddings/corrupted_embeddings --ckpt ./checkpoints/gw/<best>.ckpt --output-dir ./results/heatmaps --device cuda
poetry run python scripts/orchestrate_l3o.py --ckpt ./checkpoints/gw/<best>.ckpt --output-dir ./results/l3o --device cuda
```

## Paths (defaults)
- Raw data: `./data/mmimdb`
- Corrupted data: `./data/mmimdb_corrupted`
- Embeddings: `./embeddings/corrupted_embeddings`
- Checkpoints: `./checkpoints/gw`
- Logs: `./logs`
- Results: `./results`

## Notes
- shimmer is pulled from git (pinned commit) at install time; internet required for that fetch.
- MM_Robustness is vendored under `vendor/MM_Robustness` (LICENSE/NOTICE included); no network needed for it.
- CUDA: Poetry will pick the matching torch/torchvision wheel; ensure you have a CUDA-capable setup for training speed.

See `docs/WORKFLOW.md` for detailed steps and `docs/TROUBLESHOOTING.md` for common issues.
