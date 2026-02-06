# Troubleshooting

- **shimmer fetch fails**: ensure internet access; shimmer is pulled from git. Retry `poetry install` after network is available.
- **Permission denied during poetry lock/install**: remove stale locks like `/home/<user>/.local/share/virtualenv/py_info/...*.lock` and rerun `poetry lock` then `poetry install`.
- **CUDA OOM**: reduce batch sizes (`--batch-size` flags) in training/embedding scripts.
- **CPU only**: set `--device cpu` (much slower). Torch will fall back to CPU.
- **HF model downloads blocked**: set `HF_HOME` to a writable cache and ensure internet for first run; models: `facebook/dinov2-base`, `BAAI/bge-base-en-v1.5`.
- **ImageMagick issues**: the corruption generator uses `wand`; ensure ImageMagick libs are available. On conda, install `imagemagick` if missing.
- **Path errors**: verify the default directories exist: `./data/mmimdb`, `./data/mmimdb_corrupted`, `./embeddings/corrupted_embeddings`, `./checkpoints/gw`, `./logs`, `./results`.
