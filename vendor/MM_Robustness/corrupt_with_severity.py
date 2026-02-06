"""
Single-sample corruption wrapper for MM-Robustness image/text perturbations.

This exposes `corrupt_with_severity(image, text, severity, ...)` and applies one
random image corruption and one random text corruption by default.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Tuple
import os
import math
import random
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


IMAGE_CORRUPTIONS = [
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "speckle_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
    "stylize",
]

TEXT_CORRUPTIONS = [
    "keyboard",
    "ocr",
    "character_insert",
    "character_replace",
    "character_swap",
    "character_delete",
    "synonym_replacement",
    "word_insertion",
    "word_swap",
    "word_deletion",
    "insert_punctuation",
]


IMAGE_NAME_ALIASES = {
    "gaussian": "gaussian_noise",
    "shot": "shot_noise",
    "impulse": "impulse_noise",
    "speckle": "speckle_noise",
    "defocus": "defocus_blur",
    "glass": "glass_blur",
    "motion": "motion_blur",
    "zoom": "zoom_blur",
    "jpeg": "jpeg_compression",
    "elastic": "elastic_transform",
}

TEXT_NAME_ALIASES = {
    "ci": "character_insert",
    "cr": "character_replace",
    "cs": "character_swap",
    "cd": "character_delete",
    "sr": "synonym_replacement",
    "wi": "word_insertion",
    "wr": "word_insertion",
    "ws": "word_swap",
    "wd": "word_deletion",
    "ip": "insert_punctuation",
}


@dataclass
class TextFidelityConfig:
    enabled: bool = True
    threshold: float = 0.9
    max_tries: int = 100
    model_name: str = "sentence-transformers/paraphrase-mpnet-base-v2"
    device: Optional[str] = None


def _normalize_name(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def _pick_method(rng: random.Random, name: Optional[str], methods: list[str], aliases: dict[str, str]) -> str:
    if name is None:
        return rng.choice(methods)
    key = _normalize_name(name)
    key = aliases.get(key, key)
    if key not in methods:
        raise ValueError(f"Unknown corruption '{name}'. Valid options: {methods}")
    return key


def _coerce_pil(image: Any) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    if isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Numpy image must have shape HxWx3.")
        if image.dtype != np.uint8:
            image = image.astype(np.uint8)
        return Image.fromarray(image, mode="RGB")
    raise TypeError("image must be PIL.Image, numpy array (HxWx3), or a path.")


def _resize_for_corruption(img: Image.Image, image_size: Optional[int]) -> Image.Image:
    if image_size is None:
        return img
    return img.resize((image_size, image_size), resample=Image.BILINEAR)


def _restore_size(img: Image.Image, size: Tuple[int, int], preserve: bool) -> Image.Image:
    if not preserve or img.size == size:
        return img
    return img.resize(size, resample=Image.BILINEAR)


@lru_cache(maxsize=1)
def _imagenet_c_module():
    from image_perturbation.imagenet_c.imagenet_c import corruptions as imc
    return imc


def _apply_imagenet_c(img: Image.Image, name: str, severity: int, image_size: Optional[int], preserve_size: bool) -> Image.Image:
    imc = _imagenet_c_module()
    fn_map = {
        "gaussian_noise": imc.gaussian_noise,
        "shot_noise": imc.shot_noise,
        "impulse_noise": imc.impulse_noise,
        "speckle_noise": imc.speckle_noise,
        "defocus_blur": imc.defocus_blur,
        "glass_blur": imc.glass_blur,
        "motion_blur": imc.motion_blur,
        "zoom_blur": imc.zoom_blur,
        "snow": imc.snow,
        "frost": imc.frost,
        "fog": imc.fog,
        "brightness": imc.brightness,
        "contrast": imc.contrast,
        "elastic_transform": imc.elastic_transform,
        "pixelate": imc.pixelate,
        "jpeg_compression": imc.jpeg_compression,
    }
    if name not in fn_map:
        raise ValueError(f"Unsupported ImageNet-C corruption: {name}")

    orig_size = img.size
    resized = _resize_for_corruption(img, image_size)
    out = fn_map[name](resized, severity=severity)
    if isinstance(out, Image.Image):
        out_img = out.convert("RGB")
    else:
        out_img = Image.fromarray(np.uint8(out)).convert("RGB")
    return _restore_size(out_img, orig_size, preserve_size)


def _calc_mean_std(feat, eps=1e-5):
    size = feat.data.size()
    if len(size) != 4:
        raise ValueError("Expected 4D tensor for AdaIN.")
    n, c = size[:2]
    feat_var = feat.view(n, c, -1).var(dim=2) + eps
    feat_std = feat_var.sqrt().view(n, c, 1, 1)
    feat_mean = feat.view(n, c, -1).mean(dim=2).view(n, c, 1, 1)
    return feat_mean, feat_std


def _adaptive_instance_normalization(content_feat, style_feat):
    if content_feat.data.size()[:2] != style_feat.data.size()[:2]:
        raise ValueError("Content and style must have same batch and channel sizes.")
    size = content_feat.data.size()
    style_mean, style_std = _calc_mean_std(style_feat)
    content_mean, content_std = _calc_mean_std(content_feat)
    normalized = (content_feat - content_mean.expand(size)) / content_std.expand(size)
    return normalized * style_std.expand(size) + style_mean.expand(size)


def _build_vgg():
    import torch.nn as nn
    layers = [
        nn.Conv2d(3, 3, kernel_size=1),
        nn.ReflectionPad2d(1),
        nn.Conv2d(3, 64, kernel_size=3),
        nn.ReLU(inplace=True),
        nn.ReflectionPad2d(1),
        nn.Conv2d(64, 64, kernel_size=3),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True),
        nn.ReflectionPad2d(1),
        nn.Conv2d(64, 128, kernel_size=3),
        nn.ReLU(inplace=True),
        nn.ReflectionPad2d(1),
        nn.Conv2d(128, 128, kernel_size=3),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True),
        nn.ReflectionPad2d(1),
        nn.Conv2d(128, 256, kernel_size=3),
        nn.ReLU(inplace=True),
        nn.ReflectionPad2d(1),
        nn.Conv2d(256, 256, kernel_size=3),
        nn.ReLU(inplace=True),
        nn.ReflectionPad2d(1),
        nn.Conv2d(256, 256, kernel_size=3),
        nn.ReLU(inplace=True),
        nn.ReflectionPad2d(1),
        nn.Conv2d(256, 256, kernel_size=3),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True),
        nn.ReflectionPad2d(1),
        nn.Conv2d(256, 512, kernel_size=3),
        nn.ReLU(inplace=True),
        nn.ReflectionPad2d(1),
        nn.Conv2d(512, 512, kernel_size=3),
        nn.ReLU(inplace=True),
        nn.ReflectionPad2d(1),
        nn.Conv2d(512, 512, kernel_size=3),
        nn.ReLU(inplace=True),
        nn.ReflectionPad2d(1),
        nn.Conv2d(512, 512, kernel_size=3),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True),
        nn.ReflectionPad2d(1),
        nn.Conv2d(512, 512, kernel_size=3),
        nn.ReLU(inplace=True),
        nn.ReflectionPad2d(1),
        nn.Conv2d(512, 512, kernel_size=3),
        nn.ReLU(inplace=True),
        nn.ReflectionPad2d(1),
        nn.Conv2d(512, 512, kernel_size=3),
        nn.ReLU(inplace=True),
        nn.ReflectionPad2d(1),
        nn.Conv2d(512, 512, kernel_size=3),
        nn.ReLU(inplace=True),
    ]
    return nn.Sequential(*layers)


def _build_decoder():
    import torch.nn as nn
    layers = [
        nn.ReflectionPad2d(1),
        nn.Conv2d(512, 256, kernel_size=3),
        nn.ReLU(inplace=True),
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.ReflectionPad2d(1),
        nn.Conv2d(256, 256, kernel_size=3),
        nn.ReLU(inplace=True),
        nn.ReflectionPad2d(1),
        nn.Conv2d(256, 256, kernel_size=3),
        nn.ReLU(inplace=True),
        nn.ReflectionPad2d(1),
        nn.Conv2d(256, 256, kernel_size=3),
        nn.ReLU(inplace=True),
        nn.ReflectionPad2d(1),
        nn.Conv2d(256, 128, kernel_size=3),
        nn.ReLU(inplace=True),
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.ReflectionPad2d(1),
        nn.Conv2d(128, 128, kernel_size=3),
        nn.ReLU(inplace=True),
        nn.ReflectionPad2d(1),
        nn.Conv2d(128, 64, kernel_size=3),
        nn.ReLU(inplace=True),
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.ReflectionPad2d(1),
        nn.Conv2d(64, 64, kernel_size=3),
        nn.ReLU(inplace=True),
        nn.ReflectionPad2d(1),
        nn.Conv2d(64, 3, kernel_size=3),
    ]
    return nn.Sequential(*layers)


@dataclass
class StylizeConfig:
    style_dir: Path
    model_dir: Path
    device: str


_STYLIZE_CACHE: dict[Tuple[str, str], Any] = {}
_STYLE_LIST_CACHE: dict[str, list[Path]] = {}


def _get_stylize_model(config: StylizeConfig):
    import torch
    import torch.nn as nn

    key = (str(config.model_dir), config.device)
    if key in _STYLIZE_CACHE:
        return _STYLIZE_CACHE[key]

    decoder = _build_decoder()
    vgg = _build_vgg()

    decoder_path = config.model_dir / "decoder.pth"
    vgg_path = config.model_dir / "vgg_normalised.pth"
    if not decoder_path.exists() or not vgg_path.exists():
        raise FileNotFoundError(
            f"Stylize weights not found. Expected {decoder_path} and {vgg_path}"
        )

    device = torch.device(config.device)
    decoder.load_state_dict(torch.load(decoder_path, map_location=device))
    vgg.load_state_dict(torch.load(vgg_path, map_location=device))
    vgg = nn.Sequential(*list(vgg.children())[:31])
    decoder.eval().to(device)
    vgg.eval().to(device)

    _STYLIZE_CACHE[key] = (vgg, decoder, device)
    return _STYLIZE_CACHE[key]


def _list_style_images(style_dir: Path) -> list[Path]:
    key = str(style_dir.resolve())
    if key in _STYLE_LIST_CACHE:
        return _STYLE_LIST_CACHE[key]
    if not style_dir.exists():
        raise FileNotFoundError(f"Style directory not found: {style_dir}")
    exts = {".jpg", ".jpeg", ".png"}
    styles = [p for p in style_dir.rglob("*") if p.suffix.lower() in exts]
    if not styles:
        raise FileNotFoundError(f"No style images found in: {style_dir}")
    _STYLE_LIST_CACHE[key] = sorted(styles)
    return _STYLE_LIST_CACHE[key]


def _style_transfer(vgg, decoder, content, style, alpha: float):
    content_f = vgg(content)
    style_f = vgg(style)
    feat = _adaptive_instance_normalization(content_f, style_f)
    feat = feat * alpha + content_f * (1.0 - alpha)
    return decoder(feat)


def _apply_stylize(img: Image.Image, severity: int, rng: random.Random, config: StylizeConfig) -> Image.Image:
    import torch
    import torchvision.transforms as T

    max_content_pixels = 89_478_485
    max_content_side = 2048
    content_pixels = img.size[0] * img.size[1]
    if content_pixels > max_content_pixels or max(img.size) > max_content_side:
        print(
            f"[stylize] skip oversized content {img.size} ({content_pixels} pixels)",
            file=sys.stderr,
        )
        return img

    alpha = min(max(severity * 0.2, 0.0), 1.0)
    styles = list(_list_style_images(config.style_dir))
    style_img = None
    max_style_attempts = min(10, len(styles))
    for _ in range(max_style_attempts):
        style_path = rng.choice(styles)
        try:
            style_img = Image.open(style_path).convert("RGB")
            break
        except OSError:
            print(f"[stylize] skip unreadable style image {style_path}", file=sys.stderr)
            styles = [p for p in styles if p != style_path]
            if not styles:
                break
    if style_img is None:
        print("[stylize] no readable style images found; skipping stylize", file=sys.stderr)
        return img
    max_style_side = 512
    if max(style_img.size) > max_style_side:
        scale = max_style_side / float(max(style_img.size))
        new_size = (int(style_img.size[0] * scale), int(style_img.size[1] * scale))
        style_img = style_img.resize(new_size, Image.Resampling.LANCZOS)

    vgg, decoder, device = _get_stylize_model(config)
    to_tensor = T.ToTensor()
    to_pil = T.ToPILImage()

    content = to_tensor(img).unsqueeze(0).to(device)
    style = to_tensor(style_img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = _style_transfer(vgg, decoder, content, style, alpha)
    out = out.squeeze(0).cpu().clamp(0, 1)
    return to_pil(out)


def _unwrap_aug_text(aug_text: Any) -> str:
    if isinstance(aug_text, list):
        return str(aug_text[0]) if aug_text else ""
    return str(aug_text)


@lru_cache(maxsize=2)
def _sentence_model(name: str, device: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name, device=device)


def _default_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _semantic_similarity(base: str, candidate: str, model_name: str, device: Optional[str]) -> float:
    from sentence_transformers import util
    device = device or _default_device()
    model = _sentence_model(model_name, device)
    emb_base = model.encode(base)
    emb_cand = model.encode(candidate)
    return float(util.cos_sim(emb_cand, emb_base))


def _apply_with_fidelity(base: str, gen_fn, fidelity: TextFidelityConfig):
    if not fidelity.enabled:
        cand = _unwrap_aug_text(gen_fn())
        return cand, None, 1, False

    last_sim = None
    for attempt in range(1, fidelity.max_tries + 1):
        cand = _unwrap_aug_text(gen_fn())
        sim = _semantic_similarity(base, cand, fidelity.model_name, fidelity.device)
        last_sim = sim
        if sim >= fidelity.threshold:
            return cand, sim, attempt, False
    return base, last_sim, fidelity.max_tries, True


def _text_ratio(method: str, severity: int) -> float:
    eda_methods = {"synonym_replacement", "word_insertion", "word_swap", "word_deletion"}
    if severity <= 0:
        return 0.0
    if method in eda_methods:
        ratios = [0.10, 0.20, 0.25, 0.35, 0.45]
    else:
        ratios = [0.10, 0.20, 0.30, 0.40, 0.50]
    return ratios[severity - 1]


def _apply_text_corruption(
    text: str,
    method: str,
    severity: int,
    fidelity: TextFidelityConfig,
    rng: random.Random,
) -> Tuple[str, Optional[float], int, bool]:
    ratio = _text_ratio(method, severity)

    import nlpaug.augmenter.char as nac
    keyboard_aug = nac.KeyboardAug(aug_word_p=ratio)
    ocr_aug = nac.OcrAug(aug_word_p=ratio)
    char_augs = {
        "insert": nac.RandomCharAug(action="insert", aug_word_p=ratio),
        "substitute": nac.RandomCharAug(action="substitute", aug_word_p=ratio),
        "swap": nac.RandomCharAug(action="swap", aug_word_p=ratio),
        "delete": nac.RandomCharAug(action="delete", aug_word_p=ratio),
    }

    def gen_keyboard(input_text: str):
        return keyboard_aug.augment(input_text)

    def gen_ocr(input_text: str):
        return ocr_aug.augment(input_text)

    def gen_char(input_text: str, action: str):
        return char_augs[action].augment(input_text)

    def gen_eda(input_text: str, alpha_sr=0.0, alpha_ri=0.0, alpha_rs=0.0, p_rd=0.0):
        from text_perturbation.eda import eda
        out = eda(input_text, alpha_sr=alpha_sr, alpha_ri=alpha_ri, alpha_rs=alpha_rs, p_rd=p_rd, num_aug=1)
        return out[0] if out else input_text

    def gen_insert_punc(input_text: str):
        punctuations = [".", ",", "!", "?", ";", ":"]
        words = input_text.split(" ")
        if not words:
            return input_text
        q = rng.randint(1, int(ratio * len(words) + 1))
        qs = rng.sample(range(0, len(words)), q)
        new_words = []
        for j, word in enumerate(words):
            if j in qs:
                new_words.append(punctuations[rng.randint(0, len(punctuations) - 1)])
                new_words.append(word)
            else:
                new_words.append(word)
        return " ".join(new_words)

    generators = {
        "keyboard": gen_keyboard,
        "ocr": gen_ocr,
        "character_insert": lambda t: gen_char(t, "insert"),
        "character_replace": lambda t: gen_char(t, "substitute"),
        "character_swap": lambda t: gen_char(t, "swap"),
        "character_delete": lambda t: gen_char(t, "delete"),
        "synonym_replacement": lambda t: gen_eda(t, alpha_sr=ratio),
        "word_insertion": lambda t: gen_eda(t, alpha_ri=ratio),
        "word_swap": lambda t: gen_eda(t, alpha_rs=ratio),
        "word_deletion": lambda t: gen_eda(t, p_rd=ratio),
        "insert_punctuation": gen_insert_punc,
    }

    if method not in generators:
        raise ValueError(f"Unsupported text corruption: {method}")

    gen = generators[method]
    return _unwrap_aug_text(gen(text)), None, 1, False


def corrupt_with_severity(
    image: Optional[Any],
    text: Optional[str],
    severity: int,
    *,
    corrupt_side: Optional[str] = None,
    image_corruption: Optional[str] = None,
    text_corruption: Optional[str] = None,
    image_size: Optional[int] = 224,
    preserve_image_size: bool = True,
    rng: Optional[random.Random] = None,
    seed: Optional[int] = None,
    text_fidelity: Optional[TextFidelityConfig] = None,
    stylize_style_dir: Optional[Path] = None,
    stylize_model_dir: Optional[Path] = None,
    return_meta: bool = False,
) -> Tuple[Optional[Image.Image], Optional[str], Optional[dict[str, Any]]]:
    if severity < 0 or severity > 5:
        raise ValueError("severity must be in [0..5].")

    apply_image = True
    apply_text = True
    if corrupt_side is not None:
        side = corrupt_side.lower()
        if side in {"image", "img"}:
            apply_image, apply_text = True, False
        elif side in {"text", "txt"}:
            apply_image, apply_text = False, True
        elif side in {"both", "all"}:
            apply_image, apply_text = True, True
        elif side in {"none", "clean", "neither"}:
            apply_image, apply_text = False, False
        else:
            raise ValueError(
                "corrupt_side must be one of: image, text, both, none."
            )

    if rng is None:
        rng = random.Random(seed)
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    image_method = _pick_method(rng, image_corruption, IMAGE_CORRUPTIONS, IMAGE_NAME_ALIASES) if apply_image and image is not None else None
    text_method = _pick_method(rng, text_corruption, TEXT_CORRUPTIONS, TEXT_NAME_ALIASES) if apply_text and text is not None else None

    severity_requested = severity
    image_out = None
    effective_image_severity = severity_requested

    if image is not None:
        image_out = _coerce_pil(image)
        if apply_image and severity_requested > 0:
            if image_method == "stylize":
                style_dir = stylize_style_dir or os.getenv("MMR_STYLE_DIR")
                model_dir = Path(
                    stylize_model_dir
                    or ROOT / "image_perturbation" / "stylize-datasets" / "models"
                )
                if style_dir is None:
                    raise FileNotFoundError("stylize_style_dir or $MMR_STYLE_DIR must be set for stylize.")
                style_dir = Path(style_dir)
                env_device = os.getenv("MMR_STYLIZE_DEVICE")
                if env_device:
                    device = env_device
                else:
                    try:
                        import torch
                        device = "cuda" if torch.cuda.is_available() else "cpu"
                    except Exception:
                        device = "cpu"
                config = StylizeConfig(style_dir=style_dir, model_dir=model_dir, device=device)
                image_out = _apply_stylize(image_out, effective_image_severity, rng, config)
            else:
                image_out = _apply_imagenet_c(
                    image_out,
                    image_method,
                    effective_image_severity,
                    image_size=image_size,
                    preserve_size=preserve_image_size,
                )

    text_out = text
    text_sim = None
    text_attempts = 0
    text_failed = False
    if text is not None and apply_text and severity_requested > 0:
        fidelity = text_fidelity or TextFidelityConfig()
        if fidelity.device is None:
            fidelity.device = _default_device()
        text_out, text_sim, text_attempts, text_failed = _apply_text_corruption(
            text,
            text_method,
            severity_requested,
            fidelity,
            rng,
        )

    meta = None
    if return_meta:
        if severity_requested <= 0:
            corrupted_side = "none"
        else:
            sides = []
            if apply_image and image is not None:
                sides.append("image")
            if apply_text and text is not None:
                sides.append("text")
            if not sides:
                corrupted_side = "none"
            elif len(sides) == 2:
                corrupted_side = "both"
            else:
                corrupted_side = sides[0]
        if corrupted_side == "image":
            corruption_method: Optional[object] = image_method
        elif corrupted_side == "text":
            corruption_method = text_method
        elif corrupted_side == "both":
            corruption_method = {"image": image_method, "text": text_method}
        else:
            corruption_method = None
        meta = {
            "image_corruption": image_method,
            "text_corruption": text_method,
            "corrupted_side": corrupted_side,
            "corruption_method": corruption_method,
            "severity": severity_requested,
            "severity_requested": severity_requested,
            "severity_expanded": severity_requested,
            "image_severity": effective_image_severity if apply_image else None,
            "image_severity_requested": severity_requested if apply_image else None,
            "text_severity": severity_requested if apply_text else None,
            "text_severity_requested": severity_requested if apply_text else None,
            "text_similarity": text_sim,
            "text_attempts": text_attempts,
            "text_fidelity_failed": text_failed,
        }
    return image_out, text_out, meta


__all__ = [
    "corrupt_with_severity",
    "IMAGE_CORRUPTIONS",
    "TEXT_CORRUPTIONS",
    "TextFidelityConfig",
]
