#!/usr/bin/env python3
# dataset_aug70_nolabels.py — MM-IMDB 1.0 latents datamodule (CLIP/BLIP2, aug-70 views, NO labels)
# - Uses the official split from split.json inside the raw dataset folder.
# - Aligns with files produced by: make_mm_imdb1_clip_blip2_embeddings_aug70_batched.py
#
# View handling:
#   • "clean"  → use view 0 only  (matches original samples)
#   • "mean"   → average over all V views per original (N×D tensors)
#   • "all"    → expand each original to all V views (N*V×D tensors)
#   • "view_k" → use a specific view index k (0 ≤ k < V)
#
# Expected files (under OTHER_BACKBONES_DIR_IMDB1_AUG70):
#   mm_imdb1_globals_aug70_clip_image.npy
#   mm_imdb1_globals_aug70_clip_text.npy
#   mm_imdb1_globals_aug70_blip2_image.npy
#   mm_imdb1_globals_aug70_blip2_text.npy
#   mm_imdb1_globals_aug70_manifest.json
#   mm_imdb1_globals_aug70_aug_index.csv

from __future__ import annotations
from typing import Dict, Tuple, Literal, Iterable, Optional
from pathlib import Path
import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from lightning.pytorch import LightningDataModule
from lightning.pytorch.utilities.combined_loader import CombinedLoader

# ──────────────────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────────────────
OTHER_BACKBONES_DIR = Path(os.getenv(
    "OTHER_BACKBONES_DIR_IMDB1_AUG70",
    "./embeddings/other_backbones"
)).resolve()

DEFAULT_CLIP_IMAGE   = OTHER_BACKBONES_DIR / "mm_imdb1_globals_aug70_clip_image.npy"
# Optional clean backbone latents (unused in core release); keep relative defaults.
DEFAULT_CLIP_TEXT    = OTHER_BACKBONES_DIR / "mm_imdb1_globals_aug70_clip_text.npy"
DEFAULT_BLIP2_IMAGE  = OTHER_BACKBONES_DIR / "mm_imdb1_globals_aug70_blip2_image.npy"
DEFAULT_BLIP2_TEXT   = OTHER_BACKBONES_DIR / "mm_imdb1_globals_aug70_blip2_text.npy"

# Keep env overrides compatible with your old pipeline naming
IMAGE_LATENTS_PATH      = os.getenv("MMIMDB_IMAGE_LATENTS", str(DEFAULT_CLIP_IMAGE))
CAPTION_EMBEDDINGS_PATH = os.getenv("MMIMDB_TEXT_EMBEDS",  str(DEFAULT_CLIP_TEXT))

# Raw data root (to fetch split.json and canonical stems order)
IMDB1_DIR   = Path(os.getenv("MMIMDB1_DIR", "./data/mmimdb")).resolve()
DATASET_DIR = IMDB1_DIR / "dataset"
SPLIT_JSON  = IMDB1_DIR / "split.json"

# Corrupted embeddings (DINOv2/BGE)
CORRUPTED_EMB_DIR = Path(os.getenv(
    "MMIMDB_CORRUPTED_EMB_DIR",
    "./embeddings/corrupted_embeddings"
)).resolve()

# Corrupted embeddings (DINOv2/BGE)

# ──────────────────────────────────────────────────────────────────────────────
# Utils
# ──────────────────────────────────────────────────────────────────────────────
def _as_paths(maybe_paths: Optional[Iterable[str] | str]) -> list[Path]:
    if maybe_paths is None:
        return []
    if isinstance(maybe_paths, (str, Path)):
        return [Path(maybe_paths)]
    return [Path(p) for p in maybe_paths]

def load_npy_as_float32_tensor(file_path: str | Path) -> torch.Tensor:
    """Load .npy → contiguous float32 torch tensor."""
    print("about to load array...")
    arr = np.load(str(file_path))
    print("loaded array...")
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32, copy=True)
    else:
        arr = np.array(arr, dtype=np.float32, copy=True)
    return torch.from_numpy(arr)

def load_and_concat(base_path: str | Path, extra_paths: Optional[Iterable[str] | str] = None) -> torch.Tensor:
    """Load base npy, then (optionally) concatenate along dim 0. Validates feature dims."""
    base = load_npy_as_float32_tensor(base_path)
    base_N, base_D = base.shape
    tensors = [base]
    for p in _as_paths(extra_paths):
        t = load_npy_as_float32_tensor(p)
        if t.ndim != 2 or t.shape[1] != base_D:
            raise ValueError(f"Feature dim mismatch when concatenating '{p}': got {tuple(t.shape)}, expected (_, {base_D})")
        tensors.append(t)
    if len(tensors) == 1:
        return base
    out = torch.cat(tensors, dim=0)
    extra_total = out.shape[0] - base_N
    print(f"Concatenated {len(tensors)-1} extra file(s) to '{base_path}': base N={base_N}, +extra={extra_total} → total N={out.shape[0]}, D={out.shape[1]}")
    return out

def _guess_manifest_path(data_path: Path) -> Optional[Path]:
    """Infer manifest JSON path from any modality npy path."""
    name = data_path.name
    parent = data_path.parent
    base = (name
            .replace("_clip_image.npy", "")
            .replace("_clip_text.npy", "")
            .replace("_blip2_image.npy", "")
            .replace("_blip2_text.npy", ""))
    cand = parent / f"{base}_manifest.json"
    if cand.exists():
        return cand
    manifests = sorted(parent.glob("*_manifest.json"))
    if len(manifests) == 1:
        return manifests[0]
    return None

def _load_views_info(any_modality_path: Path, manifest_path: Optional[Path] = None) -> Tuple[int, int]:
    """Return (N_original, VIEWS) using manifest; otherwise infer from N_total and aug_index.csv."""
    if manifest_path is None:
        manifest_path = _guess_manifest_path(any_modality_path)
    if manifest_path and manifest_path.exists():
        d = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        N_total = int(d["total_rows"])
        N_orig  = int(d["original_rows"])
        V       = int(d["views_per_sample"])
        if N_total != N_orig * V:
            raise ValueError(f"Manifest mismatch: total_rows={N_total} vs original_rows*V={N_orig*V}")
        return N_orig, V

    parent = any_modality_path.parent
    name = any_modality_path.name
    base = (name
            .replace("_clip_image.npy", "")
            .replace("_clip_text.npy", "")
            .replace("_blip2_image.npy", "")
            .replace("_blip2_text.npy", ""))
    index_csv = parent / f"{base}_aug_index.csv"
    data = np.load(str(any_modality_path))
    N_total = int(data.shape[0])

    if index_csv.exists():
        try:
            import pandas as _pd
            df = _pd.read_csv(index_csv)
            V = int(df["view"].max()) + 1
            max_orig = int(df["orig_idx"].max())
            N_orig = max_orig + 1
            if N_total != N_orig * V:
                raise ValueError("Index CSV implies inconsistent N_total.")
            return N_orig, V
        except Exception:
            pass

    # Fallback: assume 70 if divisible
    V = 70
    if N_total % V != 0:
        raise ValueError(f"Cannot infer views: N_total={N_total} not divisible by assumed V=70.")
    N_orig = N_total // V
    return N_orig, V

def _list_by_suffix(root: Path, exts: tuple[str, ...]) -> list[Path]:
    out: list[Path] = []
    for e in exts:
        out += list(root.glob(f"*{e}"))
        out += list(root.glob(f"*{e.upper()}"))
    out.sort()
    return out

def _sorted_stems_from_dataset(dataset_dir: Path) -> list[str]:
    """Canonical order: sorted intersection of image/json stems (matches extractor)."""
    images = _list_by_suffix(dataset_dir, (".jpg", ".jpeg"))
    jsons  = _list_by_suffix(dataset_dir, (".json",))
    img_map = {p.stem: p for p in images}
    js_map  = {p.stem: p for p in jsons}
    stems = sorted(set(img_map) & set(js_map))
    if not stems:
        raise FileNotFoundError(f"No aligned image/json stems found in {dataset_dir}")
    return stems

def _normalize_stem_token(x, pad_width: int) -> str:
    if isinstance(x, int):
        return str(x).zfill(pad_width)
    s = str(x)
    return s if len(s) >= pad_width else s.zfill(pad_width)

def _build_indices_from_split_json(dataset_dir: Path, split_json_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Read split.json {train/dev(test)} and map to orig indices using canonical stems."""
    if not split_json_path.exists():
        raise FileNotFoundError(f"split.json not found: {split_json_path}")
    if not dataset_dir.exists():
        raise FileNotFoundError(f"dataset dir not found: {dataset_dir}")

    stems_sorted = _sorted_stems_from_dataset(dataset_dir)
    pad_width = max(len(s) for s in stems_sorted)
    stem2idx = {s: i for i, s in enumerate(stems_sorted)}

    sp = json.loads(split_json_path.read_text(encoding="utf-8"))
    train_ids = sp.get("train", [])
    val_ids   = sp.get("dev", sp.get("val", []))
    test_ids  = sp.get("test", [])

    def map_split(ids):
        idxs, missing = [], []
        for tok in ids:
            key = _normalize_stem_token(tok, pad_width)
            i = stem2idx.get(key)
            if i is None:
                missing.append(key)
            else:
                idxs.append(i)
        return np.array(sorted(set(idxs)), dtype=np.int64), missing

    idx_train, miss_tr = map_split(train_ids)
    idx_val,   miss_va = map_split(val_ids)
    idx_test,  miss_te = map_split(test_ids)

    if len(miss_tr) or len(miss_va) or len(miss_te):
        raise ValueError(
            "split.json references stems not found in dataset dir.\n"
            f"  missing train: {len(miss_tr)}  val: {len(miss_va)}  test: {len(miss_te)} "
            f"(up to 5 each) train: {miss_tr[:5]}  val: {miss_va[:5]}  test: {miss_te[:5]}"
        )

    stats = {
        "n_train": int(idx_train.size),
        "n_val":   int(idx_val.size),
        "n_test":  int(idx_test.size),
        "n_total_stems": len(stems_sorted),
    }
    print(f"[split.json] train={stats['n_train']}  val={stats['n_val']}  test={stats['n_test']}  total={stats['n_total_stems']}")
    return idx_train, idx_val, idx_test, stats

def _map_orig_to_aug_indices(idx_orig: torch.LongTensor, V: int, mode: str, view_k: int = 0) -> torch.LongTensor:
    """Map original indices to augmented-row indices for 'clean' / 'view_k' / 'all'."""
    if mode == "clean":
        return idx_orig * V + 0
    elif mode == "view_k":
        if not (0 <= view_k < V):
            raise ValueError(f"view_k={view_k} out of range [0, {V})")
        return idx_orig * V + int(view_k)
    elif mode == "all":
        arangeV = torch.arange(V, dtype=idx_orig.dtype, device=idx_orig.device)
        return (idx_orig[:, None] * V + arangeV[None, :]).reshape(-1)
    else:
        raise ValueError(f"Unsupported mode for index mapping: {mode}")

# ──────────────────────────────────────────────────────────────────────────────
# Dataset wrappers
# ──────────────────────────────────────────────────────────────────────────────
class DomainDataset(Dataset):
    """Returns a dict[str, Tensor] per item, e.g. {'image_latents': x}, {'caption_embeddings': y}, or both."""
    def __init__(self, domain_data: Dict[str, torch.Tensor]) -> None:
        self.domain_data = domain_data
        lens = [t.shape[0] for t in domain_data.values()]
        if len(set(lens)) != 1:
            raise ValueError(f"Domain tensors have mismatched lengths: {lens}")
        self._len = lens[0]

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        return {name: data[index] for name, data in self.domain_data.items()}

class GWDataModule(LightningDataModule):
    def __init__(
        self,
        val_datasets: Dict[frozenset[str], DomainDataset],
        train_datasets: Dict[frozenset[str], DomainDataset],
        batch_size: int,
        num_workers: int = 9,
        pin_memory: bool = True,
    ) -> None:
        super().__init__()
        self.batch_size = batch_size
        self.val_datasets = val_datasets
        self.train_datasets = train_datasets
        self.num_workers = num_workers
        self.pin_memory = pin_memory

    def setup_dataloaders(self, datasets: Dict[frozenset[str], DomainDataset], *, shuffle: bool):
        dls: Dict[frozenset[str], DataLoader] = {}
        for domain_set, dataset in datasets.items():
            dls[domain_set] = DataLoader(
                dataset,
                batch_size=self.batch_size,
                shuffle=shuffle,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
            )
        return dls

    def train_dataloader(self):
        train_loaders = self.setup_dataloaders(self.train_datasets, shuffle=True)
        return CombinedLoader(train_loaders, mode="min_size")

    def val_dataloader(self):
        val_loaders = self.setup_dataloaders(self.val_datasets, shuffle=False)
        return CombinedLoader(val_loaders, mode="min_size")

    def get_samples(self, split: Literal["train", "val"], amount: int) -> Dict[frozenset, Dict[str, torch.Tensor]]:
        loader = self.train_dataloader() if split == "train" else self.val_dataloader()
        batch = next(iter(loader))
        out: Dict[frozenset, Dict[str, torch.Tensor]] = {}
        for dom_set, tensors in batch.items():
            out[dom_set] = {k: v[:amount] for k, v in tensors.items()}
        return out

# ──────────────────────────────────────────────────────────────────────────────
# Builders (aug-70, NO labels)
# ──────────────────────────────────────────────────────────────────────────────
def make_datasets_aug70(
    image_latents_path: str | Path = IMAGE_LATENTS_PATH,
    caption_embeddings_path: str | Path = CAPTION_EMBEDDINGS_PATH,
    *,
    extra_image_latents: Optional[Iterable[str] | str] = None,
    extra_caption_embeddings: Optional[Iterable[str] | str] = None,
    normalize: Literal["none", "train_split"] = "none",
    view_mode: Literal["clean", "mean", "all", "view_k"] = "clean",
    view_k: int = 0,
    manifest_path: Optional[str | Path] = None,
) -> Tuple[Dict[frozenset[str], DomainDataset], Dict[frozenset[str], DomainDataset]]:
    """
    Load CLIP/BLIP2 arrays (already z-scored dataset-wise by the extractor script),
    slice with OFFICIAL split.json (ORIGINAL indices), and select/aggregate views identically
    across both modalities.
    """
    # Required files
    for p in [image_latents_path, caption_embeddings_path, SPLIT_JSON, DATASET_DIR]:
        if not Path(p).exists():
            raise FileNotFoundError(f"Required path not found: {p}")

    # Load base + optional tails
    image_all = load_and_concat(image_latents_path,      extra_image_latents)      # (N_total, D_img)
    text_all  = load_and_concat(caption_embeddings_path, extra_caption_embeddings) # (N_total, D_txt)

    # Views info
    N_orig, V = _load_views_info(Path(image_latents_path), Path(manifest_path) if manifest_path else None)
    N_total = int(image_all.shape[0])
    if N_total != N_orig * V:
        raise ValueError(f"Counts mismatch: image N_total={N_total} vs N_orig*V={N_orig*V}")
    if text_all.shape[0] != N_total:
        raise ValueError(f"text N_total={text_all.shape[0]} ≠ image N_total={N_total}")

    print(f"[aug70] Loaded arrays: image={tuple(image_all.shape)}, text={tuple(text_all.shape)} (N_orig={N_orig}, V={V})")

    # Official split (orig-level)
    idx_tr_np, idx_va_np, _idx_te_np, _stats = _build_indices_from_split_json(DATASET_DIR, SPLIT_JSON)
    if max(idx_tr_np.max(initial=0), idx_va_np.max(initial=0)) >= N_orig:
        raise ValueError(
            f"Split indices exceed original data size (N_orig={N_orig}). "
            f"max(train)={idx_tr_np.max(initial=-1)}, max(val)={idx_va_np.max(initial=-1)}."
        )
    idx_tr = torch.from_numpy(idx_tr_np).long()
    idx_va = torch.from_numpy(idx_va_np).long()

    # View selection / aggregation
    def select_views(arr: torch.Tensor, name: str):
        if view_mode == "mean":
            D = arr.shape[1]
            arr3 = arr.view(N_orig, V, D)
            a_tr = arr3.index_select(0, idx_tr).mean(dim=1)
            a_va = arr3.index_select(0, idx_va).mean(dim=1)
            return a_tr, a_va
        elif view_mode in ("clean", "view_k", "all"):
            idx_tr_aug = _map_orig_to_aug_indices(idx_tr, V, "view_k" if view_mode == "view_k" else view_mode, view_k)
            idx_va_aug = _map_orig_to_aug_indices(idx_va, V, "view_k" if view_mode == "view_k" else view_mode, view_k)
            return arr.index_select(0, idx_tr_aug), arr.index_select(0, idx_va_aug)
        else:
            raise ValueError(f"Unsupported view_mode: {view_mode}")

    img_tr, img_val = select_views(image_all, "image")
    txt_tr, txt_val = select_views(text_all,  "text")

    print(f"[aug70] Split ({view_mode}):")
    print(f"  train image_latents  : {tuple(img_tr.shape)}")
    print(f"  train caption_embeds : {tuple(txt_tr.shape)}")
    print(f"  val   image_latents  : {tuple(img_val.shape)}")
    print(f"  val   caption_embeds : {tuple(txt_val.shape)}")

    # Optional re-normalization (default: none)
    if normalize == "train_split":
        img_mean, img_std = img_tr.mean(dim=0, keepdim=True), img_tr.std(dim=0, keepdim=True)
        txt_mean, txt_std = txt_tr.mean(dim=0, keepdim=True), txt_tr.std(dim=0, keepdim=True)
        img_std[img_std == 0] = 1e-6
        txt_std[txt_std == 0] = 1e-6
        img_tr = (img_tr - img_mean) / img_std
        img_val = (img_val - img_mean) / img_std
        txt_tr = (txt_tr - txt_mean) / txt_std
        txt_val = (txt_val - txt_mean) / txt_std
        print("Applied train-split normalization to both modalities.")
    else:
        print("No extra normalization (using extractor’s dataset-wise z-scoring).")

    # Domain datasets
    train_datasets = {
        frozenset(["image_latents"]): DomainDataset({"image_latents": img_tr}),
        frozenset(["caption_embeddings"]): DomainDataset({"caption_embeddings": txt_tr}),
        frozenset(["image_latents", "caption_embeddings"]): DomainDataset({
            "image_latents": img_tr, "caption_embeddings": txt_tr
        }),
    }
    val_datasets = {
        frozenset(["image_latents", "caption_embeddings"]): DomainDataset({
            "image_latents": img_val, "caption_embeddings": txt_val
        }),
    }
    return train_datasets, val_datasets

def make_datamodule_aug70(
    batch_size: int = 2048,
    image_latents_path: str | Path = IMAGE_LATENTS_PATH,
    caption_embeddings_path: str | Path = CAPTION_EMBEDDINGS_PATH,
    *,
    extra_image_latents: Optional[Iterable[str] | str] = None,
    extra_caption_embeddings: Optional[Iterable[str] | str] = None,
    num_workers: int = 9,
    pin_memory: bool = True,
    normalize: Literal["none", "train_split"] = "none",
    view_mode: Literal["clean", "mean", "all", "view_k"] = "clean",
    view_k: int = 0,
    manifest_path: Optional[str | Path] = None,
) -> GWDataModule:
    train_datasets, val_datasets = make_datasets_aug70(
        image_latents_path=image_latents_path,
        caption_embeddings_path=caption_embeddings_path,
        extra_image_latents=extra_image_latents,
        extra_caption_embeddings=extra_caption_embeddings,
        normalize=normalize,
        view_mode=view_mode,
        view_k=view_k,
        manifest_path=manifest_path,
    )
    dm = GWDataModule(
        train_datasets=train_datasets,
        val_datasets=val_datasets,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return dm

# ──────────────────────────────────────────────────────────────────────────────
# Convenience wrappers
# ──────────────────────────────────────────────────────────────────────────────
def make_datamodule_clip_aug70(**kwargs) -> GWDataModule:
    """CLIP pair on MM-IMDb 1.0 aug-70 (image=ViT-B/32 pooled, text=clip-ViT-B-32-multilingual)."""
    return make_datamodule_aug70(
        image_latents_path=str(DEFAULT_CLIP_IMAGE),
        caption_embeddings_path=str(DEFAULT_CLIP_TEXT),
        **kwargs,
    )

def make_datamodule_blip2_aug70(**kwargs) -> GWDataModule:
    """BLIP-2 pair on MM-IMDb 1.0 aug-70 (image=Q-Former pooled, text=LM encoder pooled)."""
    return make_datamodule_aug70(
        image_latents_path=str(DEFAULT_BLIP2_IMAGE),
        caption_embeddings_path=str(DEFAULT_BLIP2_TEXT),
        **kwargs,
    )

# ──────────────────────────────────────────────────────────────────────────────
# Corrupted embeddings (DINOv2/BGE)
# ──────────────────────────────────────────────────────────────────────────────
def _load_index_rows(index_path: Path) -> list[dict]:
    rows = []
    for line in index_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows

def _select_clean_rows(rows: list[dict]) -> tuple[list[dict], torch.Tensor]:
    clean_rows = [r for r in rows if r.get("variant") == "clean"]
    if not clean_rows:
        raise ValueError("No rows matched clean variant.")
    indices = torch.tensor([r["index"] for r in clean_rows], dtype=torch.long)
    return clean_rows, indices

def _load_clean_split(
    emb_dir: Path,
    split: Literal["train", "val", "test"],
) -> Tuple[torch.Tensor, torch.Tensor, list[dict]]:
    img_path = emb_dir / f"image_embeddings_{split}.npy"
    txt_path = emb_dir / f"text_embeddings_{split}.npy"
    idx_path = emb_dir / f"index_{split}.jsonl"
    for p in (img_path, txt_path, idx_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required file: {p}")

    img_all = load_npy_as_float32_tensor(img_path)
    txt_all = load_npy_as_float32_tensor(txt_path)
    if img_all.shape[0] != txt_all.shape[0]:
        raise ValueError(f"Row mismatch: image {img_all.shape[0]} vs text {txt_all.shape[0]}")

    rows = _load_index_rows(idx_path)
    clean_rows, idx = _select_clean_rows(rows)
    img = img_all.index_select(0, idx)
    txt = txt_all.index_select(0, idx)
    return img, txt, clean_rows

def _build_label_map(rows: list[dict]) -> list[str]:
    genres: set[str] = set()
    cache: dict[str, list[str]] = {}
    for r in rows:
        meta_path = r["meta_path"]
        if meta_path not in cache:
            meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
            cache[meta_path] = meta.get("genres", [])
        for g in cache[meta_path]:
            genres.add(g)
    return sorted(genres)

def _make_label_matrix(rows: list[dict], label_map: list[str]) -> torch.Tensor:
    idx = {g: i for i, g in enumerate(label_map)}
    labels = np.zeros((len(rows), len(label_map)), dtype=np.float32)
    cache: dict[str, list[str]] = {}
    for i, r in enumerate(rows):
        meta_path = r["meta_path"]
        if meta_path not in cache:
            meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
            cache[meta_path] = meta.get("genres", [])
        for g in cache[meta_path]:
            j = idx.get(g)
            if j is not None:
                labels[i, j] = 1.0
    return torch.from_numpy(labels)

def make_datasets_corrupted(
    *,
    emb_dir: str | Path = CORRUPTED_EMB_DIR,
) -> Tuple[Dict[frozenset[str], DomainDataset], Dict[frozenset[str], DomainDataset]]:
    """
    Load DINOv2/BGE embeddings for the corrupted dataset (clean-only rows).
    Adds multi-hot genre labels as a third modality.
    """
    emb_dir = Path(emb_dir)
    img_tr, txt_tr, rows_tr = _load_clean_split(emb_dir, "train")
    img_va, txt_va, rows_va = _load_clean_split(emb_dir, "val")

    label_map = _build_label_map(rows_tr)
    label_path = emb_dir / "label_map_clean.json"
    label_path.write_text(json.dumps(label_map, indent=2), encoding="utf-8")
    labels_tr = _make_label_matrix(rows_tr, label_map)
    labels_va = _make_label_matrix(rows_va, label_map)

    train_datasets = {
        frozenset(["image_latents", "caption_embeddings", "labels"]): DomainDataset({
            "image_latents": img_tr,
            "caption_embeddings": txt_tr,
            "labels": labels_tr,
        }),
    }
    val_datasets = {
        frozenset(["image_latents", "caption_embeddings", "labels"]): DomainDataset({
            "image_latents": img_va,
            "caption_embeddings": txt_va,
            "labels": labels_va,
        }),
    }
    return train_datasets, val_datasets

def make_datamodule_corrupted(
    batch_size: int = 2048,
    *,
    emb_dir: str | Path = CORRUPTED_EMB_DIR,
    num_workers: int = 9,
    pin_memory: bool = True,
) -> GWDataModule:
    train_datasets, val_datasets = make_datasets_corrupted(
        emb_dir=emb_dir,
    )
    return GWDataModule(
        train_datasets=train_datasets,
        val_datasets=val_datasets,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

def make_datasets(
    *,
    emb_dir: str | Path = CORRUPTED_EMB_DIR,
) -> Tuple[Dict[frozenset[str], DomainDataset], Dict[frozenset[str], DomainDataset]]:
    """Default loader: clean-only corrupted embeddings + labels."""
    return make_datasets_corrupted(
        emb_dir=emb_dir,
    )

def make_datamodule(
    batch_size: int = 2048,
    *,
    emb_dir: str | Path = CORRUPTED_EMB_DIR,
    num_workers: int = 9,
    pin_memory: bool = True,
) -> GWDataModule:
    """Default datamodule: clean-only corrupted embeddings + labels."""
    return make_datamodule_corrupted(
        batch_size=batch_size,
        emb_dir=emb_dir,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
