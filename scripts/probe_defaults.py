from __future__ import annotations

from pathlib import Path
from typing import List

# Default checkpoint path (relative). Override via CLI flags.
DEFAULT_GW_CKPT = Path("./checkpoints/gw/last.ckpt")

DEFAULT_PROBE_HIDDEN_DIMS = [1024, 512]
DEFAULT_PROBE_DROPOUT = 0.3
DEFAULT_PROBE_ACTIVATION = "relu"
DEFAULT_PROBE_LR = 1e-3
DEFAULT_PROBE_WEIGHT_DECAY = 0.0
DEFAULT_PROBE_EPOCHS = 30
DEFAULT_PROBE_BATCH_SIZE = 512


def parse_hidden_dims(value: str) -> List[int]:
    if not value:
        return []
    parts = [p.strip() for p in value.split(",") if p.strip()]
    return [int(p) for p in parts]
