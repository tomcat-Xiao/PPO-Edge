"""Lightweight actor-critic networks for onboard edge inference."""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


def orthogonal_init(layer, gain: float = 1.0) -> None:
    # ``torch.linalg.qr`` is unavailable in some CPU-only PyTorch builds,
    # so use a robust Xavier initialisation instead.
    if isinstance(layer, nn.Linear):
        nn.init.xavier_uniform_(layer.weight, gain=min(gain, 1.0))
        nn.init.constant_(layer.bias, 0.0)


class WeatherEncoder(nn.Module):
    """Small 2-D CNN over the forward sensor tensor (8 x 3 x 9)."""

    def __init__(self, in_ch: int = 8, out_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, out_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).flatten(1)


class ActorCritic(nn.Module):
    def __init__(
        self,
        state_dim: int = 27,
        hidden: int = 256,
        use_weather_encoder: bool = True,
        extra_dim: int = 0,
        use_predictor: bool = False,
        predictor_hidden: int = 48,
    ):
        super().__init__()
        self.use_weather_encoder = use_weather_encoder
        self.extra_dim = int(extra_dim)
        if use_weather_encoder:
            self.weather = WeatherEncoder(8, 32)
            weather_dim = 32
        else:
            self.weather = nn.Sequential(nn.Flatten(), nn.Linear(8 * 3 * 9, 64), nn.ReLU())
            weather_dim = 64
        self.predictor = None
        if use_predictor:
            from .predictor import HazardPredictor

            self.predictor = HazardPredictor(8, 3, 9, 4, predictor_hidden)
        self.state = nn.Sequential(nn.Linear(state_dim, 64), nn.ReLU())
        self.trunk = nn.Sequential(
            nn.Linear(weather_dim + 64 + self.extra_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.actor_mean = nn.Linear(hidden, 3)
        self.log_std = nn.Parameter(torch.full((3,), -0.6))
        self.value = nn.Linear(hidden, 1)
        self.cost_value = nn.Linear(hidden, 1)
        self.apply(lambda m: orthogonal_init(m, math.sqrt(2)))
        nn.init.uniform_(self.actor_mean.weight, -0.01, 0.01)
        nn.init.constant_(self.actor_mean.bias, 0.0)
        nn.init.xavier_uniform_(self.value.weight)
        nn.init.constant_(self.value.bias, 0.0)
        nn.init.xavier_uniform_(self.cost_value.weight)
        nn.init.constant_(self.cost_value.bias, 0.0)

    def _extra(self, weather: torch.Tensor, hist, extra):
        if self.extra_dim <= 0:
            return None
        if extra is not None:
            return extra
        if self.predictor is not None and hist is not None:
            return self.predictor(hist)
        return torch.zeros((weather.shape[0], self.extra_dim), dtype=weather.dtype, device=weather.device)

    def forward(
        self,
        weather: torch.Tensor,
        state: torch.Tensor,
        hist: torch.Tensor | None = None,
        extra: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w = self.weather(weather)
        s = self.state(state)
        parts = [w, s]
        e = self._extra(weather, hist, extra)
        if e is not None:
            parts.append(e)
        h = self.trunk(torch.cat(parts, dim=-1))
        mu = self.actor_mean(h)
        v = self.value(h).squeeze(-1)
        cv = self.cost_value(h).squeeze(-1)
        return mu, v, cv

    def predict_hist(self, hist: torch.Tensor) -> torch.Tensor:
        assert self.predictor is not None
        return self.predictor(hist)

    def distribution(
        self,
        weather: torch.Tensor,
        state: torch.Tensor,
        hist: torch.Tensor | None = None,
        extra: torch.Tensor | None = None,
    ) -> Tuple[Normal, torch.Tensor, torch.Tensor]:
        mu, v, cv = self.forward(weather, state, hist=hist, extra=extra)
        std = torch.exp(self.log_std).expand_as(mu)
        return Normal(mu, std), v, cv

    @torch.no_grad()
    def act(self, weather: torch.Tensor, state: torch.Tensor, hist: torch.Tensor | None = None, deterministic: bool = False):
        dist, v, cv = self.distribution(weather, state, hist=hist)
        if deterministic:
            action = dist.mean
        else:
            action = dist.sample()
        logp = dist.log_prob(action).sum(-1)
        return action, logp, v, cv

    def evaluate_actions(self, weather, state, actions, extra=None):
        dist, v, cv = self.distribution(weather, state, extra=extra)
        logp = dist.log_prob(actions).sum(-1)
        entropy = dist.entropy().sum(-1)
        return logp, entropy, v, cv, dist.mean


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def count_macs(model: nn.Module, weather_shape=(1, 8, 3, 9), state_dim=27) -> int:
    """Estimate multiply-accumulate operations for one forward pass."""
    macs = 0
    hooks = []

    def conv_hook(module, inp, out):
        nonlocal macs
        c_in = module.in_channels
        k = module.kernel_size[0] * module.kernel_size[1]
        macs += int(out.numel() * c_in * k / module.groups)

    def linear_hook(module, inp, out):
        nonlocal macs
        macs += int(inp[0].numel() * module.out_features)

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(*weather_shape), torch.zeros(1, state_dim))
    for h in hooks:
        h.remove()
    if was_training:
        model.train()
    return int(macs)
