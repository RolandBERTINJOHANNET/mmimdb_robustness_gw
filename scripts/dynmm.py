# dynmm.py
from __future__ import annotations
import torch
from torch import nn
from typing import Dict, List, Tuple

# ── helpers ─────────────────────────────────────────────────────────────────
def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)

# ── encoders (trainable adapters) ───────────────────────────────────────────
class PerModEncoder(nn.Module):
    """
    Trainable per-modality adapters mapping pre-encoded latents → common D.
    No extra normalization; Xavier init.
    """
    def __init__(self, in_dim: int, out_dim: int, hidden: int | None = None):
        super().__init__()
        h = hidden or max(128, min(in_dim, out_dim))
        self.net = nn.Sequential(
            nn.Linear(in_dim, h), nn.GELU(),
            nn.Linear(h, out_dim),
        )
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x):  # (B, in_dim) → (B, out_dim)
        return self.net(x)

# ── fusion-level operator heads (all return D) ──────────────────────────────
class ConcatLinear(nn.Module):
    """Concat([v,t,a]) → Linear(3D→D). Xavier init."""
    def __init__(self, in_total: int, out_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_total, out_dim)
        nn.init.xavier_uniform_(self.proj.weight); nn.init.zeros_(self.proj.bias)
    def forward(self, xs: List[torch.Tensor]):  # list of (B,D_i)
        return self.proj(torch.cat(xs, dim=1))

class DynMMOps(nn.Module):
    """
    Fusion-level op pool: {sum, max, concat→Linear, v_only, t_only, attr_only}.
    Sum uses RAW sum (no ÷√k). Max is element-wise. Inputs must be (B,D).
    """
    OPS = ("sum", "max", "concat", "v_only", "t_only", "attr_only")

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.concat = ConcatLinear(3 * dim, dim)  # 3 mods → 3D → D

    def forward(self, v: torch.Tensor, t: torch.Tensor, a: torch.Tensor) -> List[torch.Tensor]:
        sum_   = v + t + a
        max_   = torch.max(torch.max(v, t), a)
        concat = self.concat([v, t, a])
        v_only = v
        t_only = t
        a_only = a
        return [sum_, max_, concat, v_only, t_only, a_only]  # len==6, each (B,D)

# ── gate (Gumbel-Softmax; global per-sample) ───────────────────────────────
class Gate(nn.Module):
    def __init__(self, dim: int, n_ops: int = 6):
        super().__init__()
        # Context = mean of encoded modalities (D); simple & effective
        self.logits = nn.Linear(dim, n_ops)
        nn.init.xavier_uniform_(self.logits.weight); nn.init.zeros_(self.logits.bias)

    def forward(self, ctx: torch.Tensor, tau: float, hard: bool = False) -> torch.Tensor:
        """
        ctx: (B, D). Returns probs (B, n_ops) via (straight-through) Gumbel-Softmax.
        """
        return torch.nn.functional.gumbel_softmax(self.logits(ctx), tau=tau, hard=hard, dim=-1)

# ── full DynMM (single fusion point, shared gate) ──────────────────────────
class DynMMFusion(nn.Module):
    """
    Single-step fusion-level DynMM:
      1) Encode each modality to D (trainable adapters).
      2) Build gate context = mean(v,t,a) ∈ R^D.
      3) Gate over {sum, max, concat, v_only, t_only, attr_only}.
      4) Weighted mixture of op outputs with Gumbel probs (soft for train; hard at eval).

    Public surface intentionally matches the existing trainer.
    """
    def __init__(self, in_dims: Dict[str, int], D: int):
        super().__init__()
        self.order = ["v_latents", "t", "attr"]  # fixed slot order
        self.enc = nn.ModuleDict({
            "v_latents": PerModEncoder(in_dims["v_latents"], D),
            "t":         PerModEncoder(in_dims["t"],         D),
            "attr":      PerModEncoder(in_dims["attr"],      D),
        })
        self.ops = DynMMOps(D)
        self.gate = Gate(D, n_ops=6)

    # parity check (±10%) vs reference param count (passed in)
    def gate_ops_param_count(self) -> int:
        return count_params(self.gate) + count_params(self.ops)

    # encode raw latents → common D
    def encode(self, x: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        v = self.enc["v_latents"](x["v_latents"])
        t = self.enc["t"](x["t"])
        a = self.enc["attr"](x["attr"])
        return v, t, a

    # main forward
    def forward(self, x: Dict[str, torch.Tensor], tau: float, hard: bool = False) -> torch.Tensor:
        v, t, a = self.encode(x)
        ctx = (v + t + a) / 3.0                         # (B,D)
        probs = self.gate(ctx, tau=tau, hard=hard)      # (B,6)
        ops_out = self.ops(v, t, a)                     # list of 6 × (B,D)
        stacked = torch.stack(ops_out, dim=1)           # (B,6,D)
        fused = torch.sum(probs.unsqueeze(-1) * stacked, dim=1)  # (B,D)
        return fused
