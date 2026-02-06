from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchmetrics.classification import AUROC, F1Score, MulticlassAccuracy, MultilabelAccuracy
from sklearn.metrics import accuracy_score


def _activation(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"Unknown activation: {name}")


def build_mlp_probe(
    input_dim: int,
    num_labels: int,
    hidden_dims: List[int],
    dropout: float,
    activation: str,
) -> nn.Module:
    dims = [input_dim] + list(hidden_dims) + [num_labels]
    layers: List[nn.Module] = []
    act = _activation(activation)
    for idx in range(len(dims) - 1):
        layers.append(nn.Linear(dims[idx], dims[idx + 1]))
        if idx < len(dims) - 2:
            layers.append(act)
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


def _make_loader(
    feats: torch.Tensor,
    labels: torch.Tensor | None,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    if labels is None:
        ds = TensorDataset(feats)
    else:
        ds = TensorDataset(feats, labels)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)


def _collect_logits(
    probe: nn.Module,
    feats: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    probe.eval()
    out: List[torch.Tensor] = []
    loader = _make_loader(feats, None, batch_size=batch_size, shuffle=False)
    with torch.inference_mode():
        for (xb,) in loader:
            xb = xb.to(device)
            out.append(probe(xb).cpu())
    return torch.cat(out, dim=0)


def eval_mlp_f1(
    probe: nn.Module,
    feats: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> float:
    num_labels = labels.shape[1]
    f1 = F1Score(task="multilabel", num_labels=num_labels, average="macro").to(device)
    loader = _make_loader(feats, labels, batch_size=batch_size, shuffle=False)
    probe.eval()
    with torch.inference_mode():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            preds = (torch.sigmoid(probe(xb)) > 0.5).to(torch.int64)
            f1.update(preds, yb.to(torch.int64))
    return float(f1.compute().cpu().item())


def train_mlp_probe(
    feats_tr: torch.Tensor,
    labels_tr: torch.Tensor,
    feats_va: torch.Tensor,
    labels_va: torch.Tensor,
    *,
    hidden_dims: List[int],
    dropout: float,
    activation: str,
    epochs: int,
    lr: float,
    weight_decay: float,
    batch_size: int,
    device: torch.device,
) -> Tuple[nn.Module, dict]:
    probe = build_mlp_probe(
        feats_tr.shape[1],
        labels_tr.shape[1],
        hidden_dims,
        dropout,
        activation,
    ).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    train_loader = _make_loader(feats_tr, labels_tr, batch_size=batch_size, shuffle=True)

    best_state = None
    best_val = -1.0
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        probe.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = probe(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

        val_f1 = eval_mlp_f1(probe, feats_va, labels_va, batch_size, device)
        if val_f1 > best_val + 1e-6:
            best_val = val_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}

    if best_state is not None:
        probe.load_state_dict(best_state, strict=True)
        probe.to(device)

    return probe, {"best_val_f1": best_val, "best_epoch": best_epoch}


def test_mlp_probe(
    probe: nn.Module,
    feats: torch.Tensor,
    labels: torch.Tensor,
    *,
    multilabel: bool,
    use_mean_accuracy: bool,
    batch_size: int,
    device: torch.device,
) -> dict:
    average = "macro" if use_mean_accuracy else "micro"
    logits = _collect_logits(probe, feats, batch_size, device).to(device)
    labels = labels.to(device)

    if multilabel:
        num_labels = labels.shape[-1]
        acc1 = MultilabelAccuracy(num_labels=num_labels, average=average).to(device)
        f1_score = F1Score(task="multilabel", num_labels=num_labels, average=average).to(device)
        f1_weighted_score = F1Score(task="multilabel", num_labels=num_labels, average="weighted").to(device)
        preds = (torch.sigmoid(logits) > 0.5).to(torch.int64)
        labels_i = labels.to(torch.int64)
        accuracy1 = float(acc1(preds, labels_i))
        f1_mean = float(f1_score(preds, labels_i))
        f1_weighted = float(f1_weighted_score(preds, labels_i))
        acc1_subset = accuracy_score(labels_i.cpu().numpy(), preds.cpu().numpy())
        return {
            "acc1": accuracy1,
            "f1_mean": f1_mean,
            "f1_weighted": f1_weighted,
            "acc1_subset": float(acc1_subset),
        }

    probs = torch.softmax(logits, dim=1)
    num_c = probs.shape[1]
    acc1 = MulticlassAccuracy(num_classes=num_c, average=average).to(device)
    acc_per_class = MulticlassAccuracy(num_classes=num_c, average=None).to(device)
    acc5 = MulticlassAccuracy(num_classes=num_c, average=average, top_k=min(num_c, 5)).to(device)
    roc_auc = AUROC(task="multiclass", num_classes=num_c).to(device)
    accuracy1 = float(acc1(probs, labels))
    accuracy5 = float(acc5(probs, labels))
    accuracy_per_class = [float(x) for x in acc_per_class(probs, labels)]
    auc = float(roc_auc(probs, labels))
    return {"acc1": accuracy1, "acc5": accuracy5, "roc_auc": auc, "acc_per_class": accuracy_per_class}
