#!/usr/bin/env python3
"""
Embed a corrupted MM-IMDB dataset with frozen DINOv2 (images) and BGE (texts).

For each split, emits:
  - image_embeddings_<split>.npy  (N, 768)
  - text_embeddings_<split>.npy   (N, 768)
  - index_<split>.jsonl           (row-aligned metadata for both arrays)

Rows are ordered per stem, with three variants per stem:
  1) clean: clean image + clean text
  2) image: corrupted image + clean text
  3) text: clean image + corrupted text
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer
from tqdm import tqdm


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _resolve_path(split_dir: Path, rel_path: str) -> Path:
    return split_dir / rel_path


def _iter_metadata(meta_dir: Path) -> Iterable[Path]:
    return sorted(meta_dir.glob("*.json"))


def _build_entries(split_dir: Path) -> list[dict]:
    meta_dir = split_dir / "metadata"
    entries = []
    for meta_path in _iter_metadata(meta_dir):
        meta = _load_json(meta_path)
        paths = meta.get("paths", {})
        cor = meta.get("corruptions", {})
        image_sev = cor.get("image", {}).get("severity_requested", cor.get("image", {}).get("severity"))
        text_sev = cor.get("text", {}).get("severity_requested", cor.get("text", {}).get("severity"))
        severity_overall = cor.get("severity")
        stem = meta.get("stem", meta_path.stem)
        split = meta.get("split", split_dir.name)
        image_methods = cor.get("image", {}).get("methods")
        if image_methods is None:
            image_methods = cor.get("image", {}).get("method")
        text_methods = cor.get("text", {}).get("methods")
        if text_methods is None:
            text_methods = cor.get("text", {}).get("method")

        clean_img = paths["clean_image"]
        clean_txt = paths["clean_text"]
        corr_img = paths["image_corrupted"]
        corr_txt = paths["text_corrupted"]

        entries.append({
            "variant": "clean",
            "stem": stem,
            "split": split,
            "image_rel": clean_img,
            "text_rel": clean_txt,
            "image_method": None,
            "text_method": None,
            "severity": 0,
            "severity_overall": severity_overall,
            "image_severity": image_sev,
            "text_severity": text_sev,
            "meta_path": str(meta_path),
        })
        entries.append({
            "variant": "image",
            "stem": stem,
            "split": split,
            "image_rel": corr_img,
            "text_rel": clean_txt,
            "image_method": image_methods,
            "text_method": None,
            "severity": image_sev if image_sev is not None else severity_overall,
            "severity_overall": severity_overall,
            "image_severity": image_sev,
            "text_severity": text_sev,
            "meta_path": str(meta_path),
        })
        entries.append({
            "variant": "text",
            "stem": stem,
            "split": split,
            "image_rel": clean_img,
            "text_rel": corr_txt,
            "image_method": None,
            "text_method": text_methods,
            "severity": text_sev if text_sev is not None else severity_overall,
            "severity_overall": severity_overall,
            "image_severity": image_sev,
            "text_severity": text_sev,
            "meta_path": str(meta_path),
        })
    return entries


def _encode_images(model, processor, device, images: list[Image.Image]) -> np.ndarray:
    inputs = processor(images=images, return_tensors="pt").to(device)
    out = model(**inputs)
    cls = out.last_hidden_state[:, 0]
    cls = F.normalize(cls, p=2, dim=1)
    return cls.detach().cpu().numpy().astype(np.float32)


def _encode_texts(model, tokenizer, device, texts: list[str], max_length: int) -> np.ndarray:
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(device)
    out = model(**inputs)
    cls = out.last_hidden_state[:, 0]
    cls = F.normalize(cls, p=2, dim=1)
    return cls.detach().cpu().numpy().astype(np.float32)


def _write_index(out_path: Path, entries: list[dict]) -> None:
    with out_path.open("w", encoding="utf-8") as fp:
        for idx, e in enumerate(entries):
            row = dict(e)
            row["index"] = idx
            fp.write(json.dumps(row, ensure_ascii=True) + "\n")


def main() -> None:
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    Image.MAX_IMAGE_PIXELS = None

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("./data/mmimdb_corrupted"),
        help="Corrupted dataset root (contains split folders).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("./embeddings/corrupted_embeddings"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max-text-length", type=int, default=512)
    parser.add_argument("--bge-model", type=str, default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--dino-model", type=str, default="facebook/dinov2-base")
    parser.add_argument("--split", type=str, default=None, choices=["train", "val", "test"])
    args = parser.parse_args()

    device = torch.device(args.device)

    tok = AutoTokenizer.from_pretrained(args.bge_model)
    txt_model = AutoModel.from_pretrained(args.bge_model).to(device).eval()
    for p in txt_model.parameters():
        p.requires_grad_(False)

    img_proc = AutoImageProcessor.from_pretrained(args.dino_model)
    img_model = AutoModel.from_pretrained(args.dino_model).to(device).eval()
    for p in img_model.parameters():
        p.requires_grad_(False)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    splits = [args.split] if args.split else ["train", "val", "test"]
    for split in splits:
        split_dir = args.dataset_dir / split
        entries = _build_entries(split_dir)
        n = len(entries)
        img_out = np.empty((n, 768), dtype=np.float32)
        txt_out = np.empty((n, 768), dtype=np.float32)

        with torch.inference_mode():
            batch_iter = range(0, n, args.batch_size)
            for start in tqdm(batch_iter, total=(n + args.batch_size - 1) // args.batch_size, desc=f"{split} batches"):
                end = min(start + args.batch_size, n)
                batch = entries[start:end]

                imgs = [
                    Image.open(_resolve_path(split_dir, e["image_rel"])).convert("RGB")
                    for e in batch
                ]
                texts = [
                    _load_text(_resolve_path(split_dir, e["text_rel"]))
                    for e in batch
                ]

                img_emb = _encode_images(img_model, img_proc, device, imgs)
                txt_emb = _encode_texts(txt_model, tok, device, texts, args.max_text_length)
                img_out[start:end] = img_emb
                txt_out[start:end] = txt_emb

        img_path = args.output_dir / f"image_embeddings_{split}.npy"
        txt_path = args.output_dir / f"text_embeddings_{split}.npy"
        idx_path = args.output_dir / f"index_{split}.jsonl"
        np.save(img_path, img_out)
        np.save(txt_path, txt_out)
        _write_index(idx_path, entries)

        print(f"[{split}] wrote {n} rows")
        print(f"[{split}] {img_path}")
        print(f"[{split}] {txt_path}")
        print(f"[{split}] {idx_path}")


if __name__ == "__main__":
    main()
