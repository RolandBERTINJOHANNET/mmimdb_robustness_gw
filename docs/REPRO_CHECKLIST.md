# Repro Checklist

- [ ] Python 3.11.x
- [ ] `poetry install` completed (shimmer fetched from git; MM_Robustness vendored)
- [ ] MM-IMDb placed at `./data/mmimdb` with `dataset/` and `split.json`
- [ ] Corrupted data generated at `./data/mmimdb_corrupted`
- [ ] Embeddings generated at `./embeddings/corrupted_embeddings`
- [ ] GW checkpoint trained at `./checkpoints/gw/<run>/...ckpt`
- [ ] Running on desired device (`cuda` recommended; otherwise `--device cpu`)
- [ ] Paths in commands match your directory layout (no absolute paths needed)
- [ ] Sufficient disk space for embeddings/checkpoints/results
