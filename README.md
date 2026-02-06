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
