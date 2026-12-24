"""Lightweight onboard hazard-field predictor.

A small GRU consumes the last ``T`` forward-sensor tensors (8 x 3 x 9 each)
and predicts the hazard rings of the next scan (4 x 3 x 9).  It is trained in
a supervised pre-training stage on transitions of the training distribution
and then frozen, so that the actor conditions on a stable short-horizon
forecast without destabilising the PPO update.  The module is deliberately
small enough for the same edge inference budget as the policy.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class HazardPredictor(nn.Module):
    def __init__(
        self,
        in_ch: int = 8,
        n_el: int = 3,
        n_az: int = 9,
        out_ch: int = 4,
        hidden: int = 48,
    ):
        super().__init__()
        self.in_ch = int(in_ch)
        self.n_el = int(n_el)
        self.n_az = int(n_az)
        self.out_ch = int(out_ch)
        self.out_dim = int(out_ch * n_el * n_az)
        frame_dim = int(in_ch * n_el * n_az)
        self.encoder = nn.Sequential(
            nn.Linear(frame_dim, 64),
            nn.ReLU(),
            nn.Linear(64, hidden),
            nn.ReLU(),
        )
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, self.out_dim))

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """seq: (B, T, 8, 3, 9) -> predicted next hazard rings (B, 108)."""
        b, t = seq.shape[0], seq.shape[1]
        x = seq.reshape(b, t, -1)
        x = self.encoder(x)
        _, h = self.gru(x)
        return self.head(h[-1])


def count_predictor_flops(model: HazardPredictor, history: int = 5) -> Tuple[int, int]:
    """Return (parameters, MACs) for one forward pass of the predictor."""
    params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    frame_dim = model.in_ch * model.n_el * model.n_az
    hidden = model.gru.hidden_size
    macs = history * (frame_dim * 64 + 64 * hidden)
    macs += 3 * (hidden * hidden + hidden * hidden + 2 * hidden)  # GRU gates, T steps
    macs += hidden * hidden + hidden * model.out_dim
    return params, int(macs)
