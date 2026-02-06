#!/usr/bin/env python3
# train_imdb1_gw_basic_corrupted.py
# ------------------------------------------------------------
# Minimal GlobalWorkspaceFusion training on MM-IMDb 1.0 corrupted embeddings.
# • Uses dataset.py corrupted DINOv2/BGE embeddings (clean-only).
# • Three-modality training (image_latents, caption_embeddings, labels).
# • No gridsearch, no probe. W&B logging ON, local checkpoints only (not uploaded).
# • CHECKPOINTS/LOGS are split by BACKBONE and RUN_NAME to avoid collisions.
# • After training, we copy the best model to:  <ckpt_dir>/<RUN_NAME>__best.ckpt
# ------------------------------------------------------------

from __future__ import annotations
import os
import math
import shutil
import json
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import numpy as np
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.loggers import WandbLogger, CSVLogger
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from torch.utils.data import DataLoader
from torchmetrics.classification import F1Score

# ---- GW bits (your codebase) ----
from shimmer import BroadcastLossCoefs
from shimmer.modules.global_workspace import GlobalWorkspaceFusion
from shimmer.modules.selection import FixedSharedSelection
from domains import BasicImageDomain, TextDomain, LabelDomain

# ---- Corrupted embeddings dataset (DINOv2/BGE) ----
from dataset import make_datamodule, CORRUPTED_EMB_DIR
from typing import List

# ============================================================
# Fixed “defaults” (no CLI)
# ============================================================
SEED       = 42
BACKBONE   = "dino_bge"
BATCH_SIZE = 512
MAX_EPOCHS = 25
VAL_CHECK  = 0.99
PRECISION  = "bf16-mixed" if torch.cuda.is_bf16_supported() else "16-mixed"

# Optim (best 512-hidden, strong-regularization config)
LR           = 1e-4
WEIGHT_DECAY = 1e-3
GRAD_CLIP    = 0.0

# Workspace / stacks (best config: MLP)
ARCH          = "resmlp"
WORKSPACE_DIM = 512
N_LAYERS      = 2
HIDDEN_DIM    = 512
DROPOUT       = 0.5

# W&B (no model upload)
WANDB_ENABLED = True
WANDB_PROJECT = "mmm-imdb-1.0"
WANDB_ENTITY  = "vanrullen-lab"

# Logging / checkpoints (LOCAL ONLY, split per-backbone)
BASE_LOG_DIR  = Path("./logs")
BASE_CKPT_DIR = Path("./checkpoints/gw")

# Run naming (prevents collisions across backbones / configs)
RUN_NAME = (
    f"gw_basic__{BACKBONE}__arch{ARCH}"
    f"__ws{WORKSPACE_DIM}__nl{N_LAYERS}__hd{HIDDEN_DIM}__do{DROPOUT}__s{SEED}"
)
LOG_DIR  = BASE_LOG_DIR / BACKBONE / RUN_NAME
CKPT_DIR = BASE_CKPT_DIR / BACKBONE / RUN_NAME

# ============================================================
# Tiny MLP stacks for encoders/decoders (kept simple)
# ============================================================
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


def make_encoder(in_dim: int, workspace_dim: int, n_layers: int, hidden: int, dropout: float) -> nn.Sequential:
    if ARCH == "mlp":
        return make_mlp(in_dim, workspace_dim, n_layers, hidden, dropout)
    if ARCH == "resmlp":
        layers = [nn.Linear(in_dim, workspace_dim), nn.GELU()]
        for _ in range(n_layers):
            layers.append(ResMLPBlock(workspace_dim, hidden, dropout))
        return nn.Sequential(*layers)
    raise ValueError(f"Unknown ARCH: {ARCH}")


def make_decoder(out_dim: int, workspace_dim: int, n_layers: int, hidden: int, dropout: float) -> nn.Sequential:
    if ARCH == "mlp":
        return make_mlp(workspace_dim, out_dim, n_layers, hidden, dropout)
    if ARCH == "resmlp":
        layers = []
        for _ in range(n_layers):
            layers.append(ResMLPBlock(workspace_dim, hidden, dropout))
        layers.append(nn.Linear(workspace_dim, out_dim))
        return nn.Sequential(*layers)
    raise ValueError(f"Unknown ARCH: {ARCH}")


def _load_index_rows(index_path: Path) -> List[dict]:
    rows: List[dict] = []
    with index_path.open() as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def _load_embeddings(
    emb_dir: Path, split: str, variants: set[str]
) -> tuple[np.ndarray, np.ndarray, List[dict]]:
    img = np.load(str(emb_dir / f"image_embeddings_{split}.npy"))
    txt = np.load(str(emb_dir / f"text_embeddings_{split}.npy"))
    rows = _load_index_rows(emb_dir / f"index_{split}.jsonl")
    selected = [r for r in rows if r.get("variant") in variants]
    indices = np.array([r["index"] for r in selected], dtype=np.int64)
    return img[indices], txt[indices], selected


def _build_label_map(rows: List[dict]) -> List[str]:
    genres = set()
    cache: Dict[str, list] = {}
    for r in rows:
        meta_path = r["meta_path"]
        if meta_path not in cache:
            with open(meta_path) as f:
                meta = json.load(f)
            cache[meta_path] = meta.get("genres", [])
        for g in cache[meta_path]:
            genres.add(g)
    return sorted(genres)


def _make_label_matrix(rows: List[dict], label_map: List[str]) -> np.ndarray:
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

# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb-dir", type=Path, default=CORRUPTED_EMB_DIR, help="Embeddings root")
    parser.add_argument("--ckpt-dir", type=Path, default=BASE_CKPT_DIR, help="Checkpoint base dir")
    parser.add_argument("--log-dir", type=Path, default=BASE_LOG_DIR, help="Logs base dir")
    parser.add_argument("--run-name", type=str, default=RUN_NAME, help="Run name")
    parser.add_argument("--device", type=str, default="cuda", help="Device for training")
    args = parser.parse_args()

    global CORRUPTED_EMB_DIR, BASE_CKPT_DIR, BASE_LOG_DIR, RUN_NAME, LOG_DIR, CKPT_DIR

    CORRUPTED_EMB_DIR = Path(args.emb_dir).resolve()
    BASE_CKPT_DIR = Path(args.ckpt_dir).resolve()
    BASE_LOG_DIR = Path(args.log_dir).resolve()
    RUN_NAME = args.run_name
    LOG_DIR = BASE_LOG_DIR / BACKBONE / RUN_NAME
    CKPT_DIR = BASE_CKPT_DIR / BACKBONE / RUN_NAME

    # Repro
    seed_everything(SEED, workers=True)

    # Datamodule (clean-only embeddings + labels)
    dm = make_datamodule(
        batch_size=BATCH_SIZE,
        num_workers=9,
        pin_memory=True,
        emb_dir=CORRUPTED_EMB_DIR,
    )

    # Shapes
    train_triple = dm.train_datasets[frozenset(["image_latents", "caption_embeddings", "labels"])]
    img_dim = int(train_triple.domain_data["image_latents"].shape[1])
    txt_dim = int(train_triple.domain_data["caption_embeddings"].shape[1])
    label_dim = int(train_triple.domain_data["labels"].shape[1])
    steps_per_epoch = math.ceil(len(train_triple) / BATCH_SIZE)

    # Domain modules (3-mod)
    domain_mods: Dict[str, nn.Module] = {
        "image_latents":      BasicImageDomain(latent_dim=img_dim),
        "caption_embeddings": TextDomain(latent_dim=txt_dim),
        "labels":             LabelDomain(num_classes=label_dim),
    }

    # Encoders / Decoders
    gw_encoders = {
        "image_latents":      make_encoder(img_dim, WORKSPACE_DIM, N_LAYERS, HIDDEN_DIM, DROPOUT),
        "caption_embeddings": make_encoder(txt_dim, WORKSPACE_DIM, N_LAYERS, HIDDEN_DIM, DROPOUT),
        "labels":             make_encoder(label_dim, WORKSPACE_DIM, N_LAYERS, HIDDEN_DIM, DROPOUT),
    }
    gw_decoders = {
        "image_latents":      make_decoder(img_dim, WORKSPACE_DIM, N_LAYERS, HIDDEN_DIM, DROPOUT),
        "caption_embeddings": make_decoder(txt_dim, WORKSPACE_DIM, N_LAYERS, HIDDEN_DIM, DROPOUT),
        "labels":             make_decoder(label_dim, WORKSPACE_DIM, N_LAYERS, HIDDEN_DIM, DROPOUT),
    }

    # Loss mix (3-mod friendly)
    loss_coefs = BroadcastLossCoefs(
        translations=1.0,   # X→Y, Y→X
        demi_cycles=0.5,    # X→Y→X, Y→X→Y (one side)
        cycles=0.5,         # full cycles (if defined)
        contrastives=0.1,   # match gridsearch decoder run
    )

    # Scheduler: disabled to match gridsearch (no schedule)
    scheduler_fn = None

    # Model
    model = GlobalWorkspaceFusion(
        domain_mods=domain_mods,
        gw_encoders=gw_encoders,
        gw_decoders=gw_decoders,
        workspace_dim=WORKSPACE_DIM,
        loss_coefs=loss_coefs,
        optim_lr=LR,
        optim_weight_decay=WEIGHT_DECAY,
        scheduler=scheduler_fn,
        scheduler_args=None,
    )

    # Loggers
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    csv_logger = CSVLogger(save_dir=str(LOG_DIR), name=RUN_NAME, flush_logs_every_n_steps=50)
    loggers = [csv_logger]

    if WANDB_ENABLED:
        wb = WandbLogger(
            project=WANDB_PROJECT,
            entity=WANDB_ENTITY,
            group=f"imdb1-gw-basic-corrupted-{BACKBONE}",
            tags=["imdb1", "corrupted", "gw", BACKBONE, "3mod"],
            log_model=False,          # ← do NOT upload checkpoints
            save_dir=str(LOG_DIR),
            name=RUN_NAME,
        )
        wb.experiment.config.update({
            "seed": SEED, "backbone": BACKBONE,
            "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS, "precision": PRECISION,
            "arch": ARCH,
            "workspace_dim": WORKSPACE_DIM, "n_layers": N_LAYERS, "hidden_dim": HIDDEN_DIM, "dropout": DROPOUT,
            "lr": LR, "weight_decay": WEIGHT_DECAY,
        }, allow_val_change=True)
        loggers.append(wb)

    # Callbacks: LR monitor + LOCAL checkpoints (best+last)
    ckpt_pattern = f"{RUN_NAME}-" + "{epoch:02d}-{step:06d}"
    lr_cb = LearningRateMonitor(logging_interval="step")
    ckpt_cb = ModelCheckpoint(
        dirpath=str(CKPT_DIR),
        filename=ckpt_pattern,
        save_last=True,
        save_top_k=3,          # keep a few best per run
        monitor="val/loss",
        mode="min",
    )

    # Trainer
    trainer = Trainer(
        logger=loggers,
        callbacks=[lr_cb, ckpt_cb],
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        max_epochs=MAX_EPOCHS,
        log_every_n_steps=50,
        val_check_interval=VAL_CHECK,
        num_sanity_val_steps=0,
        detect_anomaly=False,
        gradient_clip_val=GRAD_CLIP,
        precision=PRECISION,
        enable_checkpointing=True,
    )

    print(f"\n[IMDB1 corrupted] Training GlobalWorkspaceFusion (3-mod: image ↔ text ↔ labels) | RUN={RUN_NAME}")
    trainer.fit(model=model, datamodule=dm)

    # Resolve final artifact paths (sensible filenames)
    best_src = Path(ckpt_cb.best_model_path) if ckpt_cb.best_model_path else None
    last_src = CKPT_DIR / "last.ckpt"

    best_dst = CKPT_DIR / f"{RUN_NAME}__best.ckpt"
    last_dst = CKPT_DIR / f"{RUN_NAME}__last.ckpt"

    try:
        if best_src and best_src.exists():
            shutil.copy2(best_src, best_dst)
        if last_src.exists():
            shutil.copy2(last_src, last_dst)
    except Exception as e:
        print(f"[WARN] Could not finalize checkpoint copies: {e}")

    print("\n✅ Done.")
    print(f"   Logs dir : {LOG_DIR.resolve()}")
    print(f"   Ckpt dir : {CKPT_DIR.resolve()}")
    if best_dst.exists():
        print(f"   Best ckpt: {best_dst.resolve()}")
    else:
        print("   Best ckpt: (not found — did val run / monitor key match?)")
    if last_dst.exists():
        print(f"   Last ckpt: {last_dst.resolve()}")

    emb_dir = Path(CORRUPTED_EMB_DIR)
    label_map_path = emb_dir / "label_map_clean.json"
    img_tr_c, txt_tr_c, rows_tr_c = _load_embeddings(emb_dir, "train", {"clean"})
    if label_map_path.exists():
        label_map = json.loads(label_map_path.read_text(encoding="utf-8"))
    else:
        label_map = _build_label_map(rows_tr_c)
        label_map_path.write_text(json.dumps(label_map, indent=2), encoding="utf-8")

    img_va_c, txt_va_c, rows_va_c = _load_embeddings(emb_dir, "val", {"clean"})
    img_te_c, txt_te_c, rows_te_c = _load_embeddings(emb_dir, "test", {"clean"})
    labels_tr = _make_label_matrix(rows_tr_c, label_map)
    labels_va = _make_label_matrix(rows_va_c, label_map)
    labels_te = _make_label_matrix(rows_te_c, label_map)

    # Decoder-only eval (image+text → labels) for comparison against the probe.
    def _eval_decoder_f1(img_np, txt_np, labels_np, *, split: str, tag: str) -> float:
        f1 = F1Score(task="multilabel", num_labels=labels_np.shape[1], average="macro").to(model.device)
        selection = FixedSharedSelection().to(model.device)
        model.eval()
        with torch.inference_mode():
            for i in range(0, len(img_np), BATCH_SIZE):
                img_b = torch.from_numpy(img_np[i : i + BATCH_SIZE]).to(model.device)
                txt_b = torch.from_numpy(txt_np[i : i + BATCH_SIZE]).to(model.device)
                lab_b = torch.from_numpy(labels_np[i : i + BATCH_SIZE]).to(model.device)
                fused = model.gw_mod.encode_and_fuse(
                    {"image_latents": img_b, "caption_embeddings": txt_b},
                    selection,
                )
                logits = model.gw_mod.decode(fused, domains=["labels"])["labels"]
                preds = (torch.sigmoid(logits) > 0.5).to(torch.int64)
                f1.update(preds, lab_b.to(torch.int64))
        out = float(f1.compute().cpu().item())
        print(f"[labels] decoder F1 ({tag} {split}, macro): {out:.4f}")
        return out

    def _run_eval(tag: str) -> None:
        _eval_decoder_f1(img_tr_c, txt_tr_c, labels_tr, split="train", tag=tag)
        _eval_decoder_f1(img_va_c, txt_va_c, labels_va, split="val", tag=tag)
        _eval_decoder_f1(img_te_c, txt_te_c, labels_te, split="test", tag=tag)

    # Gridsearch used end-of-training metrics; report those first.
    _run_eval("last")

    # Note: we intentionally do NOT load the best checkpoint here.
    # Gridsearch compared end-of-training (epoch 25) metrics only.

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
