"""One-step safety projection / recovery layer.

Given the nominal policy action and the delayed onboard scan, the shield
evaluates a small candidate set with a short rollout of the same reduced-order
model.  It returns the feasible action closest to the nominal one.  Unknown
cells are treated as hazard-free; terrain is assumed to be available from an
onboard digital elevation model.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from ..atmosphere import Atmosphere
from ..sensor import Scan
from ..uav import UAVState


class SafetyShield:
    def __init__(self, cfg: Dict):
        self.risk_threshold = float(cfg.get("shield_risk_threshold", 0.30))
        self.terrain_margin = float(cfg.get("shield_terrain_margin", 0.12))
        self.horizon = int(cfg.get("shield_horizon", 2))
        self.hazard_inflation = float(cfg.get("shield_hazard_inflation", 1.0))
        self.deltas = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.45, 0.0, 0.0],
                [-0.45, 0.0, 0.0],
                [0.0, 0.45, 0.0],
                [0.0, -0.45, 0.0],
                [0.0, 0.0, 0.45],
                [0.0, 0.0, -0.45],
                [0.80, 0.55, 0.0],
                [-0.80, 0.55, 0.0],
                [0.80, -0.35, 0.0],
                [-0.80, -0.35, 0.0],
                [0.80, 0.0, 0.45],
                [-0.80, 0.0, 0.45],
                [1.0, 0.60, 0.0],
                [-1.0, 0.60, 0.0],
                [0.0, 0.80, -0.40],
                [0.60, -0.80, 0.0],
                [-0.60, -0.80, 0.0],
            ],
            dtype=np.float64,
        )
        self.last_intervened = False
        self.last_risk = 0.0

    def _rollout_batch(
        self,
        state: UAVState,
        actions: np.ndarray,
        scan: Scan,
        atmosphere: Atmosphere,
        dt: float,
        goal: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        m = actions.shape[0]
        p = np.tile(state.p[None, :], (m, 1))
        psi = np.full(m, state.psi)
        gamma = np.full(m, state.gamma)
        v = np.full(m, state.V)
        omega = np.full(m, state.omega)
        gamma_dot = np.full(m, state.gamma_dot)
        accel = np.full(m, state.accel)
        worst = np.zeros(m)
        accum = np.zeros(m)
        progress = np.zeros(m)
        for _ in range(self.horizon):
            omega_max = 9.80665 * np.tan(np.radians(35.0)) / np.maximum(v, 8.0)
            omega = omega + min(dt / 2.0, 1.0) * (actions[:, 0] * omega_max - omega)
            gamma_dot = gamma_dot + min(dt / 2.0, 1.0) * (
                actions[:, 1] * np.radians(10.0) * np.maximum(0.35, v / 23.0) - gamma_dot
            )
            accel = accel + min(dt / 3.0, 1.0) * (actions[:, 2] * 1.5 - accel)
            psi = psi + omega * dt
            gamma = np.clip(gamma + gamma_dot * dt, -np.radians(10.0), np.radians(10.0))
            v = np.clip(v + accel * dt, 17.0, 32.0)
            w = scan.wind_at(p)
            air = v[:, None] * np.stack(
                [np.cos(gamma) * np.cos(psi), np.cos(gamma) * np.sin(psi), np.sin(gamma)], axis=1
            )
            p_new = p + (air + w) * dt / 1000.0
            h = np.clip(self.hazard_inflation * scan.hazard_at(p_new), 0.0, 1.0)
            worst = np.maximum(worst, h)
            accum += h
            direction = goal[None, :] - p
            norm = np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-6)
            progress += np.sum((p_new - p) * direction / norm, axis=1)
            p = p_new
        mean_h = accum / self.horizon
        terrain = atmosphere.terrain_clearance(p)
        risk = np.maximum(worst, 0.65 * mean_h)
        risk = risk + np.where(terrain < self.terrain_margin, 10.0 + 10.0 * (self.terrain_margin - terrain), 0.0)
        return risk, progress

    def project(
        self,
        state: UAVState,
        nominal_action: np.ndarray,
        scan: Scan,
        atmosphere: Atmosphere,
        dt: float,
        goal: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        base = np.clip(np.asarray(nominal_action, dtype=np.float64).reshape(3), -1.0, 1.0)
        candidates = np.clip(base[None, :] + self.deltas, -1.0, 1.0)
        risks, progress = self._rollout_batch(state, candidates, scan, atmosphere, dt, goal)
        base_risk = float(risks[0])
        self.last_risk = base_risk
        if base_risk <= self.risk_threshold:
            self.last_intervened = False
            return base, {"shield_intervened": 0.0, "shield_risk": base_risk, "shield_action_delta": 0.0}
        feasible = np.where(risks <= self.risk_threshold)[0]
        if len(feasible):
            scores = 0.5 * np.sum((candidates[feasible] - base[None, :]) ** 2, axis=1) - 0.05 * progress[feasible]
            best_idx = int(feasible[np.argmin(scores)])
        else:
            scores = risks + 0.02 * np.sum((candidates - base[None, :]) ** 2, axis=1) - 0.01 * progress
            best_idx = int(np.argmin(scores))
        best = candidates[best_idx]
        self.last_intervened = True
        return best, {
            "shield_intervened": 1.0,
            "shield_risk": base_risk,
            "shield_action_delta": float(np.linalg.norm(best - base)),
        }
