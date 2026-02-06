#!/usr/bin/env python3
"""
Create a corrupted MM-IMDB dataset (image/text) with sampled severities and metadata.

For each sample, emits clean, image-corrupted, and text-corrupted variants.

Output layout:
  <out>/<split>/
    images_clean/<stem>.jpg
    images_corrupted/<stem>__si<image_severity>.jpg
    texts_clean/<stem>.txt
    texts_corrupted/<stem>__st<text_severity>.txt
    metadata/<stem>__si<image_severity>__st<text_severity>.json
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import random
import re
from pathlib import Path
from typing import Optional

from PIL import Image

def _configure_magick_env() -> None:
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if not conda_prefix:
        return
    os.environ.setdefault("MAGICK_HOME", conda_prefix)
    os.environ["LD_LIBRARY_PATH"] = f"{conda_prefix}/lib:" + os.environ.get("LD_LIBRARY_PATH", "")
    os.environ.setdefault("WAND_MAGICK_LIBRARY_SUFFIX", "-7.Q16HDRI")
    for lib in (
        "libMagickWand-7.Q16HDRI.so.10.0.2",
        "libMagickWand-7.Q16HDRI.so.10",
        "libMagickWand-7.Q16HDRI.so",
        "libMagickCore-7.Q16HDRI.so.10.0.2",
        "libMagickCore-7.Q16HDRI.so.10",
        "libMagickCore-7.Q16HDRI.so",
    ):
        path = os.path.join(conda_prefix, "lib", lib)
        if os.path.exists(path):
            try:
                ctypes.CDLL(path)
            except OSError:
                pass


_configure_magick_env()

from MM_Robustness.corrupt_with_severity import (
    IMAGE_CORRUPTIONS,
    TEXT_CORRUPTIONS,
    TextFidelityConfig,
    corrupt_with_severity,
)

LLM_VOICES = ["formal", "casual", "passive", "active"]


def _list_by_suffix(directory: Path, suffixes: tuple[str, ...]) -> list[Path]:
    paths = []
    for suffix in suffixes:
        paths.extend(directory.glob(f"*{suffix}"))
    return paths


def _sorted_stems_from_dataset(dataset_dir: Path) -> list[str]:
    images = _list_by_suffix(dataset_dir, (".jpg", ".jpeg"))
    jsons = _list_by_suffix(dataset_dir, (".json",))
    img_map = {p.stem: p for p in images}
    js_map = {p.stem: p for p in jsons}
    stems = sorted(set(img_map) & set(js_map))
    if not stems:
        raise FileNotFoundError(f"No aligned image/json stems found in {dataset_dir}")
    return stems


def _normalize_stem_token(x, pad_width: int) -> str:
    if isinstance(x, int):
        return str(x).zfill(pad_width)
    s = str(x)
    return s if len(s) >= pad_width else s.zfill(pad_width)


def _build_indices_from_split_json(dataset_dir: Path, split_json_path: Path) -> tuple[list[int], list[int], list[int]]:
    if not split_json_path.exists():
        raise FileNotFoundError(f"split.json not found: {split_json_path}")
    if not dataset_dir.exists():
        raise FileNotFoundError(f"dataset dir not found: {dataset_dir}")

    stems_sorted = _sorted_stems_from_dataset(dataset_dir)
    pad_width = max(len(s) for s in stems_sorted)
    stem2idx = {s: i for i, s in enumerate(stems_sorted)}

    sp = json.loads(split_json_path.read_text(encoding="utf-8"))
    train_ids = sp.get("train", [])
    val_ids = sp.get("dev", sp.get("val", []))
    test_ids = sp.get("test", [])

    def map_split(ids):
        idxs, missing = [], []
        for tok in ids:
            key = _normalize_stem_token(tok, pad_width)
            i = stem2idx.get(key)
            if i is None:
                missing.append(key)
            else:
                idxs.append(i)
        return sorted(set(idxs)), missing

    idx_train, miss_tr = map_split(train_ids)
    idx_val, miss_va = map_split(val_ids)
    idx_test, miss_te = map_split(test_ids)

    if miss_tr or miss_va or miss_te:
        raise ValueError(
            "split.json references stems not found in dataset dir.\n"
            f"  missing train: {len(miss_tr)}  val: {len(miss_va)}  test: {len(miss_te)} "
            f"(up to 5 each) train: {miss_tr[:5]}  val: {miss_va[:5]}  test: {miss_te[:5]}"
        )

    print(
        f"[split.json] train={len(idx_train)}  val={len(idx_val)}  "
        f"test={len(idx_test)}  total={len(stems_sorted)}"
    )
    return idx_train, idx_val, idx_test


def _find_image_path(dataset_dir: Path, stem: str) -> Path:
    jpg = dataset_dir / f"{stem}.jpg"
    if jpg.exists():
        return jpg
    jpeg = dataset_dir / f"{stem}.jpeg"
    if jpeg.exists():
        return jpeg
    raise FileNotFoundError(f"Missing image for stem {stem}")


def _load_plot_text(json_path: Path) -> str:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    plot = data.get("plot", "") or ""
    if isinstance(plot, list):
        plot = " ".join(x for x in plot if isinstance(x, str))
    return str(plot)


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _split_sentences(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def _voice_instruction(voice: str) -> str:
    if voice == "formal":
        return (
            "Use formal, academic phrasing. "
            "Restructure the sentence: reorder clauses, change the sentence opening, "
            "and alter the grammatical construction."
        )
    if voice == "casual":
        return (
            "Use casual, conversational phrasing. "
            "Restructure the sentence: reorder clauses, change the sentence opening, "
            "and alter the grammatical construction."
        )
    if voice == "passive":
        return (
            "Convert the sentence to passive voice. "
            "Restructure the sentence so the patient/theme is the subject."
        )
    return (
        "Convert the sentence to active voice. "
        "Restructure the sentence so the agent/actor is the subject."
    )


class LLMRewriter:
    def __init__(
        self,
        model_id: str,
        model_type: str,
        device: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        load_4bit: bool,
        load_8bit: bool,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
        from transformers import BitsAndBytesConfig

        self.model_type = model_type
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        self.use_device_map = self.device.type == "cuda"

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if model_type == "seq2seq":
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                model_id,
                torch_dtype=self.dtype,
                device_map="auto" if self.use_device_map else None,
            )
        else:
            bnb_config = None
            if load_4bit or load_8bit:
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=load_4bit,
                    load_in_8bit=load_8bit,
                    bnb_4bit_compute_dtype=self.dtype,
                )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=self.dtype,
                device_map="auto" if self.use_device_map else None,
                quantization_config=bnb_config,
            )
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        if not self.use_device_map:
            self.model = self.model.to(self.device)
        self.model.eval()

    def _build_prompts(self, sentences: list[str], voice: str) -> list[str]:
        voice_instr = _voice_instruction(voice)
        prompts = []
        for s in sentences:
            prompts.append(
                (
                    f"Rewrite the sentence from scratch into very {voice} style. "
                    f"{voice_instr} "
                    f"Use completely different wording while keeping the same meaning. "
                    f"Do not copy any 3-word span from the original. "
                    f"Change the syntactic structure (e.g., reorder clauses or invert phrasing). "
                    f"Output only the rewritten sentence with no preamble, labels, or quotes. "
                    f'Sentence: "{s}"'
                )
            )
        return prompts

    def rewrite_sentences(self, sentences: list[str], voice: str) -> list[str]:
        import torch

        prompts = self._build_prompts(sentences, voice)
        if self.model_type == "causal" and hasattr(self.tokenizer, "apply_chat_template"):
            messages = [
                [
                    {"role": "system", "content": "You are a precise sentence rewriter. Output only the rewrite."},
                    {"role": "user", "content": p},
                ]
                for p in prompts
            ]
            inputs = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            if isinstance(inputs, torch.Tensor):
                inputs = {"input_ids": inputs}
        else:
            inputs = self.tokenizer(
                prompts,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )

        if not self.use_device_map:
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
        else:
            target_device = next(self.model.parameters()).device
            inputs = {k: v.to(target_device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=self.temperature,
                top_p=self.top_p,
                num_beams=1,
                repetition_penalty=1.2,
                no_repeat_ngram_size=3,
                encoder_no_repeat_ngram_size=4 if self.model_type == "seq2seq" else None,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        if self.model_type == "causal":
            input_ids = inputs["input_ids"]
            gen = outputs[:, input_ids.shape[1] :]
            decoded = self.tokenizer.batch_decode(gen, skip_special_tokens=True)
        else:
            decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        return decoded


def _maybe_init_llm(args) -> Optional[LLMRewriter]:
    if not args.llm_text:
        return None
    return LLMRewriter(
        model_id=args.llm_model_id,
        model_type=args.llm_model_type,
        device=args.llm_device,
        max_new_tokens=args.llm_max_new_tokens,
        temperature=args.llm_temperature,
        top_p=args.llm_top_p,
        load_4bit=args.llm_load_4bit,
        load_8bit=args.llm_load_8bit,
    )

def _prepare_split_dirs(split_dir: Path) -> dict[str, Path]:
    dirs = {
        "images_clean": split_dir / "images_clean",
        "images_corrupted": split_dir / "images_corrupted",
        "texts_clean": split_dir / "texts_clean",
        "texts_corrupted": split_dir / "texts_corrupted",
        "metadata": split_dir / "metadata",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def _relpath(path: Path, base: Path) -> str:
    return str(path.relative_to(base))


def _image_suffix(severity: int) -> str:
    return f"__si{severity}"


def _text_suffix(severity: int) -> str:
    return f"__st{severity}"


def _pair_suffix(image_severity: int, text_severity: int) -> str:
    return f"{_image_suffix(image_severity)}{_text_suffix(text_severity)}"


def _uniform_sample_with_replacement(rng: random.Random, items: list[str], k: int) -> list[str]:
    if k <= 0 or not items:
        return []
    return [rng.choice(items) for _ in range(k)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("./data/mmimdb/dataset"),
        help="Path to MM-IMDB dataset folder containing *.jpg/*.json",
    )
    parser.add_argument(
        "--split-json",
        type=Path,
        default=Path("./data/mmimdb/split.json"),
        help="Path to split.json",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=224, help="Resize before corruption")
    parser.add_argument("--style-dir", type=Path, default=None, help="Style images dir for stylize")
    parser.add_argument("--seed", type=int, default=0, help="Base RNG seed")
    parser.add_argument("--limit", type=int, default=None, help="Max samples per split")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs")
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--llm-text", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--llm-model-type", type=str, default="causal", choices=["seq2seq", "causal"])
    parser.add_argument("--llm-model-id", type=str, default="mistralai/Mixtral-8x7B-Instruct-v0.1")
    parser.add_argument("--llm-device", type=str, default="cuda")
    parser.add_argument("--llm-max-new-tokens", type=int, default=128)
    parser.add_argument("--llm-temperature", type=float, default=0.9)
    parser.add_argument("--llm-top-p", type=float, default=0.9)
    parser.add_argument("--llm-load-4bit", action="store_true")
    parser.add_argument("--llm-load-8bit", action="store_true")
    args = parser.parse_args()

    severity_levels = [1, 2, 3, 4, 5]
    count_levels = [1, 2, 3]
    print(f"[severity] severity_levels={severity_levels} count_levels={count_levels}")

    style_dir = args.style_dir
    if style_dir is None:
        env_style = os.getenv("MMR_STYLE_DIR")
        style_dir = Path(env_style) if env_style else None
    if style_dir is None:
        raise ValueError(
            "Stylize must be enabled. Set --style-dir or MMR_STYLE_DIR."
        )

    image_methods = list(IMAGE_CORRUPTIONS)
    text_methods = list(TEXT_CORRUPTIONS)
    if args.llm_text:
        llm_methods = [f"llm_{v}" for v in LLM_VOICES]
        text_methods.extend(llm_methods)

    llm = _maybe_init_llm(args)
    print(f"[llm] enabled={args.llm_text} model={args.llm_model_id}")

    stems_sorted = _sorted_stems_from_dataset(args.dataset_dir)
    idx_train, idx_val, idx_test = _build_indices_from_split_json(
        args.dataset_dir,
        args.split_json,
    )

    splits = {
        "train": idx_train,
        "val": idx_val,
        "test": idx_test,
    }

    for split_name, idxs in splits.items():
        if args.limit is not None:
            idxs = idxs[: args.limit]
        split_dir = args.output_dir / split_name
        dirs = _prepare_split_dirs(split_dir)
        total = len(idxs)
        image_severity_counts = {s: 0 for s in severity_levels}
        text_severity_counts = {s: 0 for s in severity_levels}
        print(f"[{split_name}] start  total={total}  output={split_dir}")
        for count, idx in enumerate(idxs, start=1):
            stem = stems_sorted[idx]
            img_path = _find_image_path(args.dataset_dir, stem)
            json_path = args.dataset_dir / f"{stem}.json"
            if not json_path.exists():
                raise FileNotFoundError(f"Missing json for stem {stem}")

            out_clean_img = dirs["images_clean"] / f"{stem}.jpg"
            out_clean_txt = dirs["texts_clean"] / f"{stem}.txt"

            image_sev_rng = random.Random(args.seed + idx * 100 + 7)
            text_sev_rng = random.Random(args.seed + idx * 100 + 9)
            image_count_rng = random.Random(args.seed + idx * 100 + 11)
            text_count_rng = random.Random(args.seed + idx * 100 + 13)
            image_severity = image_sev_rng.choice(severity_levels)
            text_severity = text_sev_rng.choice(severity_levels)
            image_chain_count = image_count_rng.choice(count_levels)
            text_chain_count = text_count_rng.choice(count_levels)
            image_severity_counts[image_severity] += 1
            text_severity_counts[text_severity] += 1
            image_suffix = _image_suffix(image_severity)
            text_suffix = _text_suffix(text_severity)
            pair_suffix = _pair_suffix(image_severity, text_severity)
            out_corr_img = dirs["images_corrupted"] / f"{stem}{image_suffix}.jpg"
            out_corr_txt = dirs["texts_corrupted"] / f"{stem}{text_suffix}.txt"
            out_meta = dirs["metadata"] / f"{stem}{pair_suffix}.json"

            if (
                not args.overwrite
                and out_corr_img.exists()
                and out_corr_txt.exists()
                and out_meta.exists()
            ):
                if count == 1 or count % args.log_every == 0 or count == total:
                    print(
                        f"[{split_name}] {count}/{total} skip "
                        f"stem={stem} image_s={image_severity} text_s={text_severity}"
                    )
                continue

            image = Image.open(img_path).convert("RGB")
            clean_text = _load_plot_text(json_path)
            orig_meta = json.loads(json_path.read_text(encoding="utf-8"))

            out_clean_img.parent.mkdir(parents=True, exist_ok=True)
            if args.overwrite or not out_clean_img.exists():
                image.save(out_clean_img)
            if args.overwrite or not out_clean_txt.exists():
                _write_text(out_clean_txt, clean_text)

            image_rng = random.Random(args.seed + idx * 100 + image_severity * 2 + 1)
            text_rng = random.Random(args.seed + idx * 100 + text_severity * 2 + 2)
            image_methods_chain = _uniform_sample_with_replacement(image_rng, image_methods, image_chain_count)
            text_methods_chain = _uniform_sample_with_replacement(text_rng, text_methods, text_chain_count)

            if count == 1 or count % args.log_every == 0 or count == total:
                print(
                    f"[{split_name}] {count}/{total} process "
                    f"stem={stem} image_s={image_severity} text_s={text_severity} "
                    f"image_methods={image_methods_chain} text_methods={text_methods_chain}"
                )

            if image_severity > 0 and image_methods_chain:
                img_out = image
                for method in image_methods_chain:
                    step_rng = random.Random(image_rng.randint(0, 2**31 - 1))
                    img_out, _, _ = corrupt_with_severity(
                        img_out,
                        None,
                        image_severity,
                        corrupt_side="image",
                        image_corruption=method,
                        image_size=args.image_size,
                        stylize_style_dir=style_dir,
                        rng=step_rng,
                        return_meta=False,
                    )
                    if img_out is None:
                        raise RuntimeError(f"Image corruption failed for stem {stem}")
                img_out.save(out_corr_img)
            else:
                img_out = image
                img_out.save(out_corr_img)

            txt_out = clean_text
            if text_severity > 0 and text_methods_chain:
                for method in text_methods_chain:
                    if method.startswith("llm_"):
                        if llm is None:
                            raise RuntimeError("LLM text corruption requested but LLM is not initialized.")
                        voice = method.replace("llm_", "")
                        sentences = _split_sentences(txt_out)
                        rewritten = llm.rewrite_sentences(sentences, voice)
                        txt_out = " ".join(rewritten)
                    else:
                        step_rng = random.Random(text_rng.randint(0, 2**31 - 1))
                        _, txt_out, _ = corrupt_with_severity(
                            None,
                            txt_out,
                            text_severity,
                            corrupt_side="text",
                            text_corruption=method,
                            image_size=args.image_size,
                            stylize_style_dir=style_dir,
                            rng=step_rng,
                            text_fidelity=TextFidelityConfig(enabled=False),
                            return_meta=False,
                        )
            _write_text(out_corr_txt, txt_out or "")

            meta = {
                "genres": orig_meta.get("genres", []),
                "split": split_name,
                "stem": stem,
                "corruptions": {
                    "image": {
                        "methods": image_methods_chain,
                        "num_corruptions": image_chain_count,
                        "severity": image_severity,
                    },
                    "text": {
                        "methods": text_methods_chain,
                        "num_corruptions": text_chain_count,
                        "severity": text_severity,
                    },
                },
            }
            meta["paths"] = {
                "clean_image": _relpath(out_clean_img, split_dir),
                "clean_text": _relpath(out_clean_txt, split_dir),
                "image_corrupted": _relpath(out_corr_img, split_dir),
                "text_corrupted": _relpath(out_corr_txt, split_dir),
            }

            out_meta.write_text(json.dumps(meta, ensure_ascii=True), encoding="utf-8")

            if count % args.log_every == 0 or count == total:
                print(f"[{split_name}] {count}/{total}")
        print(
            f"[{split_name}] severity_counts image={image_severity_counts} "
            f"text={text_severity_counts}"
        )


if __name__ == "__main__":
    main()
