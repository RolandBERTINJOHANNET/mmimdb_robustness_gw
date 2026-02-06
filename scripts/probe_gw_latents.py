#!/usr/bin/env python3
"""
Compute GW fused latents for clean MM-IMDb and evaluate a linear probe.
Runs over checkpoints (default: newest checkpoint only).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from math import log10
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from warnings import simplefilter

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression as sk_LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit, ShuffleSplit
from sklearn.multioutput import MultiOutputClassifier
from torchmetrics.classification import AUROC, F1Score, MulticlassAccuracy, MultilabelAccuracy

from shimmer import BroadcastLossCoefs
from shimmer.modules.global_workspace import GlobalWorkspaceFusion
from shimmer.modules.selection import FixedSharedSelection
from domains import BasicImageDomain, TextDomain, LabelDomain
from probe_defaults import (
    DEFAULT_GW_CKPT,
    DEFAULT_PROBE_ACTIVATION,
    DEFAULT_PROBE_BATCH_SIZE,
    DEFAULT_PROBE_DROPOUT,
    DEFAULT_PROBE_EPOCHS,
    DEFAULT_PROBE_HIDDEN_DIMS,
    DEFAULT_PROBE_LR,
    DEFAULT_PROBE_WEIGHT_DECAY,
    parse_hidden_dims,
)
from probe_mlp import test_mlp_probe, train_mlp_probe


simplefilter("ignore", category=ConvergenceWarning)

SEVERITY_MAX_ONLY = True


def _variant_severity(row: dict) -> int | None:
    variant = row.get("variant")
    if variant == "image":
        return row.get("image_severity")
    if variant == "text":
        return row.get("text_severity")
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--probe-epochs", type=int, default=DEFAULT_PROBE_EPOCHS)
    parser.add_argument("--probe-lr", type=float, default=DEFAULT_PROBE_LR)
    parser.add_argument("--probe-weight-decay", type=float, default=DEFAULT_PROBE_WEIGHT_DECAY)
    parser.add_argument("--probe-arch", type=str, default="mlp", choices=["mlp", "linear"])
    parser.add_argument(
        "--probe-hidden-dims",
        type=str,
        default=",".join(str(x) for x in DEFAULT_PROBE_HIDDEN_DIMS),
    )
    parser.add_argument("--probe-dropout", type=float, default=DEFAULT_PROBE_DROPOUT)
    parser.add_argument("--probe-activation", type=str, default=DEFAULT_PROBE_ACTIVATION)
    parser.add_argument("--probe-batch-size", type=int, default=DEFAULT_PROBE_BATCH_SIZE)
    parser.add_argument("--ckpt-roots", type=str, default="checkpoints_imdb1_basic_corrupted,checkpoints_imdb1_grid_corrupted,checkpoints_imdb1_best_corrupted")
    parser.add_argument("--ckpt-pattern", type=str, default="**/*.ckpt")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_GW_CKPT)
    parser.add_argument("--all-ckpts", action="store_true", help="Evaluate all checkpoints (default: newest only)")
    parser.add_argument("--use-sklearn", action="store_true", default=True, help="Use scikit-learn for linear probing")
    parser.add_argument("--fastsearch", action="store_true", help="Skip the second cost sweep")
    parser.add_argument("--max-iter", type=int, default=None, help="Max iter for logistic regression")
    parser.add_argument("--holdout-fraction", type=float, default=0.6)
    parser.add_argument("--combine-trainval", action="store_true", default=True)
    parser.add_argument("--use-mean-accuracy", action="store_true", default=True)
    parser.add_argument("--multilabel", action="store_true", default=True, help="Treat labels as multilabel")
    parser.add_argument("--sk-verbose", action="store_true")
    parser.add_argument("--logging-level", type=str, default="INFO")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--target-severity", type=int, default=5)
    parser.add_argument("--num-corruptions", type=int, default=None, choices=[1, 2, 3, 4])
    return parser.parse_args()


def load_index_rows(index_path: Path) -> List[dict]:
    rows = []
    with index_path.open() as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def filter_variant_rows(
    rows: List[dict], variants: set[str], *, severity_max_only: bool
) -> List[dict]:
    selected = [r for r in rows if r.get("variant") in variants]
    if not severity_max_only:
        return selected
    max_sev = None
    for r in selected:
        sev = _variant_severity(r)
        if sev is None:
            continue
        if max_sev is None or sev > max_sev:
            max_sev = sev
    if max_sev is None:
        return selected
    return [r for r in selected if r.get("severity") == max_sev]


def load_embeddings(
    emb_dir: Path, split: str, variants: set[str]
) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
    img = np.load(str(emb_dir / f"image_embeddings_{split}.npy"))
    txt = np.load(str(emb_dir / f"text_embeddings_{split}.npy"))
    rows = load_index_rows(emb_dir / f"index_{split}.jsonl")
    selected_rows = filter_variant_rows(rows, variants, severity_max_only=SEVERITY_MAX_ONLY)
    indices = np.array([r["index"] for r in selected_rows], dtype=np.int64)
    return img[indices], txt[indices], selected_rows


def build_label_map(train_rows: List[dict]) -> List[str]:
    genres = set()
    for r in train_rows:
        meta_path = r["meta_path"]
        with open(meta_path) as f:
            meta = json.load(f)
        for g in meta.get("genres", []):
            genres.add(g)
    return sorted(genres)


def make_label_matrix(rows: List[dict], label_map: List[str]) -> np.ndarray:
    idx = {g: i for i, g in enumerate(label_map)}
    labels = np.zeros((len(rows), len(label_map)), dtype=np.float32)
    cache: Dict[str, list] = {}
    for i, r in enumerate(rows):
        meta_path = r["meta_path"]
        if meta_path not in cache:
            with open(meta_path) as f:
                meta = json.load(f)
            cache[meta_path] = meta.get("genres", [])
        for g in cache[meta_path]:
            j = idx.get(g)
            if j is not None:
                labels[i, j] = 1.0
    return labels


def chance_f1_mean(
    train_labels: torch.Tensor,
    test_labels: torch.Tensor,
    multilabel: bool,
    use_mean_accuracy: bool,
    seed: int = 48,
) -> float:
    if not multilabel:
        num_classes = int(train_labels.max().item()) + 1
        return 1.0 / max(1, num_classes)
    average = "macro" if use_mean_accuracy else "micro"
    num_labels = train_labels.shape[-1]
    probs = train_labels.float().mean(dim=0)
    gen = torch.Generator().manual_seed(seed)
    preds = (torch.rand(test_labels.shape, generator=gen) < probs).to(test_labels.device)
    f1_score = F1Score(task="multilabel", num_labels=num_labels, average=average).to(test_labels.device)
    return float(f1_score(preds, test_labels).cpu().item())


def parse_config_from_name(name: str) -> dict | None:
    m = re.search(r"arch(?P<arch>mlp|resmlp)", name)
    if not m:
        return None
    try:
        return {
            "arch": m.group("arch"),
            "ws": int(re.search(r"__ws(?P<ws>\\d+)", name).group("ws")),
            "n_layers": int(re.search(r"__nl(?P<nl>\\d+)", name).group("nl")),
            "hidden": int(re.search(r"__hd(?P<hd>\\d+)", name).group("hd")),
            "dropout": float(re.search(r"__do(?P<do>[0-9.]+)", name).group("do")),
        }
    except Exception:
        return None


def infer_config_from_state_dict(state: dict) -> dict:
    prefix = "gw_mod.gw_encoders.image_latents."
    arch = "resmlp" if any(k.startswith(prefix) and ".norm." in k for k in state) else "mlp"

    def _indices_with(suffix: str) -> List[int]:
        idxs = set()
        for k in state:
            if k.startswith(prefix) and k.endswith(suffix):
                rest = k[len(prefix) :]
                part = rest.split(".")[0]
                if part.isdigit():
                    idxs.add(int(part))
        return sorted(idxs)

    if arch == "resmlp":
        block_idxs = _indices_with("norm.weight")
        n_layers = len(block_idxs)
        ws = state[f"{prefix}0.weight"].shape[0]
        hidden = state[f"{prefix}{block_idxs[0]}.fc1.weight"].shape[0] if block_idxs else ws
        dropout = 0.1
    else:
        linear_idxs = _indices_with("weight")
        n_layers = max(0, len(linear_idxs) - 1)
        last_idx = max(linear_idxs)
        ws = state[f"{prefix}{last_idx}.weight"].shape[0]
        hidden = state[f"{prefix}{linear_idxs[0]}.weight"].shape[0] if n_layers > 0 else ws
        dropout = 0.1

    return {"arch": arch, "ws": ws, "n_layers": n_layers, "hidden": hidden, "dropout": dropout}


class ResMLPBlock(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        h = self.norm(x)
        h = self.fc1(h)
        h = self.act(h)
        h = self.drop(h)
        h = self.fc2(h)
        return x + h


def make_mlp(in_dim: int, out_dim: int, n_layers: int, hidden: int, dropout: float) -> nn.Sequential:
    dims = [in_dim] + [hidden] * max(0, n_layers) + [out_dim]
    layers = []
    for idx in range(len(dims) - 1):
        layers.append(nn.Linear(dims[idx], dims[idx + 1]))
        if idx < len(dims) - 2:
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


def make_encoder(in_dim: int, ws: int, n_layers: int, hidden: int, dropout: float, arch: str) -> nn.Sequential:
    if arch == "mlp":
        return make_mlp(in_dim, ws, n_layers, hidden, dropout)
    if arch == "resmlp":
        layers = [nn.Linear(in_dim, ws), nn.GELU()]
        for _ in range(n_layers):
            layers.append(ResMLPBlock(ws, hidden, dropout))
        return nn.Sequential(*layers)
    raise ValueError(f"Unknown arch: {arch}")


def make_decoder(out_dim: int, ws: int, n_layers: int, hidden: int, dropout: float, arch: str) -> nn.Sequential:
    if arch == "mlp":
        return make_mlp(ws, out_dim, n_layers, hidden, dropout)
    if arch == "resmlp":
        layers = []
        for _ in range(n_layers):
            layers.append(ResMLPBlock(ws, hidden, dropout))
        layers.append(nn.Linear(ws, out_dim))
        return nn.Sequential(*layers)
    raise ValueError(f"Unknown arch: {arch}")


def _has_label_domain(state: dict) -> bool:
    return any(k.startswith("gw_mod.gw_encoders.labels.") for k in state)


def _infer_label_dim(state: dict) -> int | None:
    prefix = "gw_mod.gw_decoders.labels."
    max_idx = None
    out_dim = None
    for k, v in state.items():
        if not k.startswith(prefix):
            continue
        rest = k[len(prefix) :]
        if rest.count(".") != 1:
            continue
        idx_str, suffix = rest.split(".", 1)
        if not idx_str.isdigit() or suffix != "weight":
            continue
        if v.ndim != 2:
            continue
        idx = int(idx_str)
        if max_idx is None or idx > max_idx:
            max_idx = idx
            out_dim = int(v.shape[0])
    return out_dim


def build_model(
    ckpt_path: Path, img_dim: int, txt_dim: int, label_dim: int | None = None
) -> GlobalWorkspaceFusion:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    name = ckpt_path.parent.name
    cfg = parse_config_from_name(name)
    if cfg is None:
        cfg = infer_config_from_state_dict(ckpt["state_dict"])

    state = ckpt["state_dict"]
    has_labels = _has_label_domain(state)
    if has_labels and label_dim is None:
        label_dim = _infer_label_dim(state)
        if label_dim is None:
            raise RuntimeError("Could not infer label_dim from checkpoint state_dict.")

    domain_mods: Dict[str, nn.Module] = {
        "image_latents": BasicImageDomain(latent_dim=img_dim),
        "caption_embeddings": TextDomain(latent_dim=txt_dim),
    }
    gw_encoders = {
        "image_latents": make_encoder(img_dim, cfg["ws"], cfg["n_layers"], cfg["hidden"], cfg["dropout"], cfg["arch"]),
        "caption_embeddings": make_encoder(txt_dim, cfg["ws"], cfg["n_layers"], cfg["hidden"], cfg["dropout"], cfg["arch"]),
    }
    gw_decoders = {
        "image_latents": make_decoder(img_dim, cfg["ws"], cfg["n_layers"], cfg["hidden"], cfg["dropout"], cfg["arch"]),
        "caption_embeddings": make_decoder(txt_dim, cfg["ws"], cfg["n_layers"], cfg["hidden"], cfg["dropout"], cfg["arch"]),
    }
    if has_labels:
        domain_mods["labels"] = LabelDomain(num_classes=int(label_dim))
        gw_encoders["labels"] = make_encoder(
            int(label_dim), cfg["ws"], cfg["n_layers"], cfg["hidden"], cfg["dropout"], cfg["arch"]
        )
        gw_decoders["labels"] = make_decoder(
            int(label_dim), cfg["ws"], cfg["n_layers"], cfg["hidden"], cfg["dropout"], cfg["arch"]
        )
    loss_coefs = BroadcastLossCoefs(
        translations=1.0, demi_cycles=0.5, cycles=0.5, contrastives=0.05, fused=1.0
    )
    model = GlobalWorkspaceFusion(
        domain_mods=domain_mods,
        gw_encoders=gw_encoders,
        gw_decoders=gw_decoders,
        workspace_dim=cfg["ws"],
        loss_coefs=loss_coefs,
        optim_lr=1e-3,
        optim_weight_decay=0.0,
        scheduler=None,
        scheduler_args=None,
    )
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def fused_latents(
    model: GlobalWorkspaceFusion,
    img: np.ndarray,
    txt: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    selection = FixedSharedSelection().to(device)
    out: List[torch.Tensor] = []
    for i in tqdm(range(0, len(img), batch_size), desc="fusing", leave=False):
        img_b = torch.from_numpy(img[i : i + batch_size]).to(device)
        txt_b = torch.from_numpy(txt[i : i + batch_size]).to(device)
        with torch.inference_mode():
            fused = model.gw_mod.encode_and_fuse(
                {"image_latents": img_b, "caption_embeddings": txt_b}, selection
            )
        out.append(fused.cpu())
    return torch.cat(out, dim=0).numpy()


def train_probe_classifier(
    train_feats: torch.Tensor,
    train_labels: torch.Tensor,
    test_feats: torch.Tensor,
    test_labels: torch.Tensor,
    val_feats: Optional[torch.Tensor] = None,
    val_labels: Optional[torch.Tensor] = None,
    multilabel: bool = True,
    holdout_fraction: float = 0.6,
    use_mean_accuracy: bool = True,
    sk_verbose: bool = False,
    max_iter: int = 100,
    combine_trainval: bool = True,
    use_sklearn: bool = True,
    fastsearch: bool = False,
    logging_level: str = "INFO",
) -> tuple[object, dict]:
    start = time.time()
    logger = logging.getLogger("Linear probing")
    logger.setLevel(logging_level)
    if val_feats is None or val_labels is None:
        if multilabel:
            train_idx, val_idx = next(
                ShuffleSplit(train_size=holdout_fraction, random_state=48).split(
                    np.ones((len(train_feats), 1))
                )
            )
        else:
            train_idx, val_idx = next(
                StratifiedShuffleSplit(train_size=holdout_fraction, random_state=48).split(
                    np.ones((len(train_feats), 1)),
                    train_labels.cpu().numpy(),
                )
            )
        val_feats = train_feats[val_idx]
        val_labels = train_labels[val_idx]
        train_feats = train_feats[train_idx]
        train_labels = train_labels[train_idx]

    classifier, best_cost = train_linear_probe(
        train_feats,
        train_labels,
        val_feats,
        val_labels,
        use_mean_accuracy,
        sk_verbose,
        max_iter=max_iter,
        combine_trainval=combine_trainval,
        use_sklearn=use_sklearn,
        multilabel=multilabel,
        fastsearch=fastsearch,
        logger=logger,
    )

    train_scores = test_linear_probe(
        classifier,
        train_feats,
        train_labels,
        use_mean_accuracy,
        use_sklearn=use_sklearn,
        multilabel=multilabel,
        logger=logger,
    )
    val_scores = test_linear_probe(
        classifier,
        val_feats,
        val_labels,
        use_mean_accuracy,
        use_sklearn=use_sklearn,
        multilabel=multilabel,
        logger=logger,
    )
    test_scores = test_linear_probe(
        classifier,
        test_feats,
        test_labels,
        use_mean_accuracy,
        use_sklearn=use_sklearn,
        multilabel=multilabel,
        logger=logger,
    )

    logger.debug(f"Time taken {time.time() - start:.2f}s")
    return classifier, {
        "best_cost": best_cost,
        "train": train_scores,
        "val": val_scores,
        "test": test_scores,
    }


def train_linear_probe(
    train_feats: torch.Tensor,
    train_labels: torch.Tensor,
    valid_feats: torch.Tensor,
    valid_labels: torch.Tensor,
    use_mean_accuracy: bool = True,
    sk_verbose: bool = False,
    max_iter: int = 100,
    combine_trainval: bool = True,
    use_sklearn: bool = True,
    multilabel: bool = False,
    fastsearch: bool = False,
    logger=None,
) -> tuple[object, float]:
    if logger is None:
        logger = logging.getLogger("Linear probing")
    device = train_feats.device
    average = "macro" if use_mean_accuracy else "micro"
    if multilabel:
        num_labels = train_labels.shape[-1]
        acc_meter = F1Score(task="multilabel", num_labels=num_labels, average=average).to(device)
    else:
        num_c = len(train_labels.unique())
        acc_meter = MulticlassAccuracy(num_classes=num_c, average=average).to(device)

    costs = [1e-6, 1e-4, 1e-2, 1, 1e2, 1e4, 1e6]
    logger.debug(f"First sweep with costs: {costs}")

    accuracies = []
    for cost in costs:
        classifier = _fit_logreg(
            train_feats, train_labels, cost, sk_verbose, max_iter, use_sklearn, multilabel
        )
        if use_sklearn:
            predictions = torch.from_numpy(
                classifier.predict(valid_feats.cpu().numpy())
            ).to(device)
        else:
            predictions = classifier.predict_proba(valid_feats)
        accuracy = acc_meter(predictions, valid_labels)
        accuracies.append(float(accuracy))
        acc_meter.reset()
        logger.debug(f"Cost = {cost}, Top-1 accuracy = {accuracy:.3f}")

    best_accuracy = max(accuracies)
    best_cost = costs[accuracies.index(best_accuracy)]

    if not fastsearch:
        costs = torch.logspace(log10(best_cost) - 2, log10(best_cost) + 2, 29)
        costs = costs[(costs >= 1e-6) & (costs <= 1e6)].tolist()
        accuracies = {best_cost: best_accuracy}

        logger.debug("Performing second sweep as a binary search around best cost.")
        logger.debug(f"Initial search space: {[round(c, 3) for c in costs]}")

        while len(costs) > 1:
            cost_25 = costs[len(costs) // 4]
            cost_50 = costs[len(costs) // 2]
            cost_75 = costs[-len(costs) // 4]
            logger.debug(
                f"Half interval mid-points: {cost_25=:.3f}, {cost_50=:.3f}, {cost_75=:.3f}"
            )

            for cost in [cost_25, cost_50, cost_75]:
                if cost not in accuracies:
                    classifier = _fit_logreg(
                        train_feats,
                        train_labels,
                        cost,
                        sk_verbose,
                        max_iter,
                        use_sklearn,
                        multilabel,
                    )
                    if use_sklearn:
                        predictions = torch.from_numpy(
                            classifier.predict(valid_feats.cpu().numpy())
                        ).to(device)
                        acc = acc_meter(predictions, valid_labels)
                    else:
                        predictions = classifier.predict_proba(valid_feats)
                        acc = acc_meter(predictions, valid_labels)
                    accuracies[cost] = float(acc)
                    acc_meter.reset()

                logger.debug(f"Cost = {round(cost, 3)}, Top-1 accuracy = {accuracies[cost]:.3f}")

            max_acc = max(accuracies[cost_25], accuracies[cost_50], accuracies[cost_75])
            costs = (
                costs[: len(costs) // 2]
                if max_acc == accuracies[cost_25]
                else costs[len(costs) // 2 :]
                if max_acc == accuracies[cost_75]
                else costs[len(costs) // 4 : -len(costs) // 4]
            )
            logger.debug(f"Reduced search space, costs: {[round(c, 3) for c in costs]}")

        best_cost, best_accuracy = max(accuracies.items(), key=lambda k: k[1])

    logger.debug(f"Best cost = {best_cost:.3f}, Top-1 accuracy = {best_accuracy:.3f}")

    if combine_trainval:
        trainval_feats = torch.cat([train_feats, valid_feats], dim=0)
        trainval_labels = torch.cat([train_labels, valid_labels], dim=0)
        final_classifier = _fit_logreg(
            trainval_feats,
            trainval_labels,
            best_cost,
            sk_verbose,
            max_iter,
            use_sklearn,
            multilabel,
        )
    else:
        final_classifier = _fit_logreg(
            train_feats,
            train_labels,
            best_cost,
            sk_verbose,
            max_iter,
            use_sklearn,
            multilabel,
        )

    return final_classifier, float(best_cost)


def test_linear_probe(
    linear_classifier,
    test_feats: torch.Tensor,
    test_labels: torch.Tensor,
    use_mean_accuracy: bool,
    use_sklearn: bool = False,
    num_classes: Optional[int] = None,
    multilabel: bool = False,
    logger=None,
) -> dict:
    if logger is None:
        logger = logging.getLogger("Linear probing")
    average = "macro" if use_mean_accuracy else "micro"
    device = test_feats.device
    if multilabel:
        num_labels = test_labels.shape[-1]
        acc1 = MultilabelAccuracy(num_labels=num_labels, average=average).to(device)
        f1_score = F1Score(task="multilabel", num_labels=num_labels, average=average).to(device)
        f1_weighted_score = F1Score(task="multilabel", num_labels=num_labels, average="weighted").to(device)
        if use_sklearn:
            predictions = torch.as_tensor(
                linear_classifier.predict(test_feats.cpu().numpy())
            ).to(device)
        else:
            predictions = linear_classifier.predict(test_feats)
        accuracy1 = float(acc1(predictions, test_labels))
        f1_mean = float(f1_score(predictions, test_labels))
        f1_weighted = float(f1_weighted_score(predictions, test_labels))
        acc1_sklearn = accuracy_score(test_labels.cpu().numpy(), predictions.cpu().numpy())
        logger.info(
            "Test acc@1/acc@1(subset)/f1-score/f1-weighted: "
            f"{accuracy1:.3f}/{acc1_sklearn:.3f}/{f1_mean:.3f}/{f1_weighted:.3f}"
        )
        return {
            "acc1": accuracy1,
            "f1_mean": f1_mean,
            "f1_weighted": f1_weighted,
            "acc1_subset": acc1_sklearn,
        }

    num_c = len(set(test_labels.cpu().numpy())) if num_classes is None else num_classes
    acc1 = MulticlassAccuracy(num_classes=num_c, average=average).to(device)
    acc_per_class = MulticlassAccuracy(num_classes=num_c, average=None).to(device)
    acc5 = MulticlassAccuracy(num_classes=num_c, average=average, top_k=min(num_c, 5)).to(device)
    roc_auc = AUROC(task="multiclass", num_classes=num_c).to(device)
    if use_sklearn:
        predictions = torch.as_tensor(
            linear_classifier.predict_proba(test_feats.cpu().numpy())
        ).to(device)
    else:
        predictions = linear_classifier.predict_proba(test_feats)
    accuracy1 = float(acc1(predictions, test_labels))
    accuracy5 = float(acc5(predictions, test_labels))
    accuracy_per_class = [float(x) for x in acc_per_class(predictions, test_labels)]
    auc = float(roc_auc(predictions, test_labels))
    logger.info(
        "Test acc@1/acc@5/acc_per_class/roc_auc: "
        f"{accuracy1:.3f}/{accuracy5:.3f}/{accuracy_per_class}/{auc}"
    )
    return {"acc1": accuracy1, "acc5": accuracy5, "roc_auc": auc}


def group_indices_by_method(rows: List[dict], key: str) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        method = r.get(key)
        if method is None:
            continue
        if isinstance(method, (list, tuple)):
            seen = set()
            for m in method:
                if m is None or m in seen:
                    continue
                groups.setdefault(m, []).append(i)
                seen.add(m)
        else:
            groups.setdefault(method, []).append(i)
    return groups


def _num_corruptions_for_rows(rows: List[dict], side: str) -> list[Optional[int]]:
    cache: dict[str, dict] = {}
    out: list[Optional[int]] = []
    for r in rows:
        meta_path = r.get("meta_path")
        if not meta_path:
            out.append(None)
            continue
        meta = cache.get(meta_path)
        if meta is None:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            cache[meta_path] = meta
        out.append(meta.get("corruptions", {}).get(side, {}).get("num_corruptions"))
    return out


def _fit_logreg(
    feats: torch.Tensor,
    labels: torch.Tensor,
    cost: float,
    verbose: bool = False,
    max_iter: int = 100,
    use_sklearn: bool = False,
    multilabel: bool = False,
) -> object:
    if not use_sklearn:
        raise NotImplementedError("Only scikit-learn logistic regression is supported.")
    classifier = sk_LogisticRegression(C=cost, max_iter=max_iter, verbose=verbose)
    if multilabel:
        classifier = MultiOutputClassifier(classifier)
    feats_np = feats.cpu().numpy()
    labels_np = labels.cpu().numpy()
    classifier.fit(feats_np, labels_np)
    return classifier


def collect_ckpts(roots: Iterable[Path], pattern: str) -> List[Path]:
    ckpts = []
    for root in roots:
        if not root.exists():
            continue
        ckpts.extend(root.rglob(pattern))
    return sorted(set(ckpts))


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.max_iter is None:
        args.max_iter = args.probe_epochs

    clean_variants = {"clean"}
    img_tr, txt_tr, rows_tr = load_embeddings(args.emb_dir, "train", clean_variants)
    img_va, txt_va, rows_va = load_embeddings(args.emb_dir, "val", clean_variants)
    img_te, txt_te, rows_te = load_embeddings(args.emb_dir, "test", clean_variants)

    label_map = build_label_map(rows_tr)
    labels_tr = make_label_matrix(rows_tr, label_map)
    labels_va = make_label_matrix(rows_va, label_map)
    labels_te = make_label_matrix(rows_te, label_map)

    with open(args.output_dir / "label_map_clean.json", "w") as f:
        json.dump(label_map, f, indent=2)

    if args.ckpt is not None:
        if not args.ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")
        ckpts = [args.ckpt]
    else:
        ckpt_roots = [Path(p.strip()) for p in args.ckpt_roots.split(",") if p.strip()]
        ckpts = collect_ckpts(ckpt_roots, args.ckpt_pattern)
    if args.limit:
        ckpts = ckpts[: args.limit]
    if not ckpts:
        raise FileNotFoundError("No checkpoints found with the provided roots/pattern.")
    if not args.all_ckpts:
        latest = max(ckpts, key=lambda p: p.stat().st_mtime)
        ckpts = [latest]

    leaderboard = []
    for ckpt in ckpts:
        print(f"\n[ckpt] {ckpt}")
        model = build_model(ckpt, img_tr.shape[1], txt_tr.shape[1], label_dim=len(label_map)).to(device)

        fused_tr = fused_latents(model, img_tr, txt_tr, device, args.batch_size)
        fused_va = fused_latents(model, img_va, txt_va, device, args.batch_size)
        fused_te = fused_latents(model, img_te, txt_te, device, args.batch_size)

        feats_tr = torch.from_numpy(fused_tr).to(torch.float32)
        feats_va = torch.from_numpy(fused_va).to(torch.float32)
        feats_te = torch.from_numpy(fused_te).to(torch.float32)
        labs_tr_f = torch.from_numpy(labels_tr).to(torch.float32)
        labs_va_f = torch.from_numpy(labels_va).to(torch.float32)
        labs_te_f = torch.from_numpy(labels_te).to(torch.float32)
        labs_tr_i = labs_tr_f.to(torch.int64)
        labs_va_i = labs_va_f.to(torch.int64)
        labs_te_i = labs_te_f.to(torch.int64)

        probe_model = None
        classifier = None
        if args.probe_arch == "mlp":
            hidden_dims = parse_hidden_dims(args.probe_hidden_dims)
            probe, probe_meta = train_mlp_probe(
                feats_tr,
                labs_tr_f,
                feats_va,
                labs_va_f,
                hidden_dims=hidden_dims,
                dropout=args.probe_dropout,
                activation=args.probe_activation,
                epochs=args.probe_epochs,
                lr=args.probe_lr,
                weight_decay=args.probe_weight_decay,
                batch_size=args.probe_batch_size,
                device=device,
            )
            probe_model = probe
            clean_metrics = {
                "best_cost": float("nan"),
                "best_epoch": probe_meta["best_epoch"],
                "train": test_mlp_probe(
                    probe,
                    feats_tr,
                    labs_tr_i,
                    multilabel=args.multilabel,
                    use_mean_accuracy=args.use_mean_accuracy,
                    batch_size=args.probe_batch_size,
                    device=device,
                ),
                "val": test_mlp_probe(
                    probe,
                    feats_va,
                    labs_va_i,
                    multilabel=args.multilabel,
                    use_mean_accuracy=args.use_mean_accuracy,
                    batch_size=args.probe_batch_size,
                    device=device,
                ),
                "test": test_mlp_probe(
                    probe,
                    feats_te,
                    labs_te_i,
                    multilabel=args.multilabel,
                    use_mean_accuracy=args.use_mean_accuracy,
                    batch_size=args.probe_batch_size,
                    device=device,
                ),
            }
        else:
            classifier, clean_metrics = train_probe_classifier(
                feats_tr,
                labs_tr_i,
                feats_te,
                labs_te_i,
                val_feats=feats_va,
                val_labels=labs_va_i,
                multilabel=args.multilabel,
                holdout_fraction=args.holdout_fraction,
                use_mean_accuracy=args.use_mean_accuracy,
                sk_verbose=args.sk_verbose,
                max_iter=args.max_iter,
                combine_trainval=args.combine_trainval,
                use_sklearn=args.use_sklearn,
                fastsearch=args.fastsearch,
                logging_level=args.logging_level,
            )

        clean_row = {
            "ckpt": str(ckpt),
            "run": ckpt.parent.name,
            "variant": "clean",
            "best_cost": clean_metrics["best_cost"],
        }
        if "best_epoch" in clean_metrics:
            clean_row["best_epoch"] = clean_metrics["best_epoch"]
        clean_row.update({f"train_{k}": v for k, v in clean_metrics["train"].items()})
        clean_row.update({f"val_{k}": v for k, v in clean_metrics["val"].items()})
        clean_row.update({f"test_{k}": v for k, v in clean_metrics["test"].items()})
        leaderboard.append(clean_row)
        with open(args.output_dir / "leaderboard.jsonl", "a") as f:
            f.write(json.dumps(clean_row) + "\n")

        plot_dir = Path("plots")
        plot_dir.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
        plot_data = {
            "image": {"variants": {"image"}, "method_key": "image_method", "ax": axes[0]},
            "text": {"variants": {"text"}, "method_key": "text_method", "ax": axes[1]},
        }
        clean_line = clean_row.get("test_f1_mean", None)
        counts = [args.num_corruptions] if args.num_corruptions is not None else [1, 2, 3, 4]
        for side, cfg in plot_data.items():
            img_te_c, txt_te_c, rows_te_c = load_embeddings(args.emb_dir, "test", cfg["variants"])
            labels_te_c = make_label_matrix(rows_te_c, label_map)
            fused_te_c = fused_latents(model, img_te_c, txt_te_c, device, args.batch_size)
            feats_te_c = torch.from_numpy(fused_te_c).to(torch.float32)
            labs_te_c_i = torch.from_numpy(labels_te_c).to(torch.int64)
            labs_te_c_f = torch.from_numpy(labels_te_c).to(torch.float32)

            severity_key = "image_severity" if side == "image" else "text_severity"
            num_corrs = _num_corruptions_for_rows(rows_te_c, side)
            idxs_by_count: dict[int, list[int]] = {c: [] for c in counts}
            idxs_all: list[int] = []
            for i, r in enumerate(rows_te_c):
                if r.get(severity_key) != args.target_severity:
                    continue
                n = num_corrs[i]
                if n in idxs_by_count:
                    idxs_by_count[n].append(i)
                    idxs_all.append(i)

            count_scores = {}
            for count in counts:
                idxs = idxs_by_count.get(count, [])
                if not idxs:
                    count_scores[count] = {"f1_mean": float("nan")}
                    continue
                feats_m = feats_te_c[idxs]
                if args.probe_arch == "mlp":
                    scores = test_mlp_probe(
                        probe_model,
                        feats_m,
                        labs_te_c_i[idxs],
                        multilabel=args.multilabel,
                        use_mean_accuracy=args.use_mean_accuracy,
                        batch_size=args.probe_batch_size,
                        device=device,
                    )
                else:
                    scores = test_linear_probe(
                        classifier,
                        feats_m,
                        labs_te_c_i[idxs],
                        args.use_mean_accuracy,
                        use_sklearn=args.use_sklearn,
                        multilabel=args.multilabel,
                    )
                count_scores[count] = scores

            chance = None
            if idxs_all:
                chance = chance_f1_mean(
                    labs_tr_i,
                    labs_te_c_i[idxs_all],
                    multilabel=args.multilabel,
                    use_mean_accuracy=args.use_mean_accuracy,
                )
            ax = cfg["ax"]
            labels = [str(c) for c in counts]
            values = [count_scores[c].get("f1_mean", float("nan")) for c in counts]
            ax.bar(labels, values, color="#4C78A8")
            if chance is not None:
                ax.axhline(chance, color="#666666", linestyle="--", linewidth=1.5, label="chance")
            if clean_line is not None:
                ax.axhline(clean_line, color="#2CA02C", linestyle="-", linewidth=1.5, label="clean")
            ax.set_title(f"{side} corruption (test, severity={args.target_severity})")
            ax.set_xlabel("num_corruptions")
            ax.set_ylabel("F1 mean" if side == "image" else "")
            ax.tick_params(axis="x", rotation=0)
            ax.legend(loc="lower right")

            for count, scores in count_scores.items():
                row = {
                    "ckpt": str(ckpt),
                    "run": ckpt.parent.name,
                    "variant": side,
                    "method": f"n={count}",
                    "num_corruptions": count,
                    "best_cost": clean_metrics["best_cost"],
                }
                row.update({f"test_{k}": v for k, v in scores.items()})
                leaderboard.append(row)
                with open(args.output_dir / "leaderboard.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")

        fig.tight_layout()
        plot_path = plot_dir / f"probe_corruption_breakdown_{ckpt.parent.name}.png"
        fig.savefig(plot_path, dpi=200)
        plt.close(fig)
        print(f"Wrote {plot_path}")

    leaderboard = sorted(leaderboard, key=lambda r: (r.get("variant", ""), r.get("method", "")))
    leaderboard_jsonl = args.output_dir / "leaderboard.jsonl"
    leaderboard_sorted = args.output_dir / "leaderboard_sorted.json"
    with open(leaderboard_sorted, "w") as f:
        json.dump(leaderboard, f, indent=2)

    print(f"\nWrote {leaderboard_jsonl}")
    print(f"Wrote {leaderboard_sorted}")
    print("\nLeaderboard (sorted by variant/method):")
    for row in leaderboard:
        print(
            f"{row['run']}[{row.get('variant', 'n/a')} {row.get('method', '')}]: "
            f"best_cost={row.get('best_cost', 0.0):.3f} "
            f"test_f1_mean={row.get('test_f1_mean', 0.0):.4f}"
        )


if __name__ == "__main__":
    main()
