"""Shared short-horizon rollout used by sampling-based baselines."""
from __future__ import annotations

import numpy as np

from ..atmosphere import Atmosphere
from ..sensor import Scan
from ..uav import UAVState


def rollout_sequences(
    state: UAVState,
    sequences: np.ndarray,
    scan: Scan,
    atmosphere: Atmosphere,
    dt: float = 1.0,
) -> dict:
    """Roll out a batch of action sequences with estimated wind/hazard.

    sequences: (M, H, 3)
    Returns arrays of terminal positions, worst/mean sensed hazard, progress,
    terrain clearance and action energy.
    """
    seqs = np.asarray(sequences, dtype=np.float64)
    m, h, _ = seqs.shape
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
    action_energy = np.zeros(m)
    for k in range(h):
        a = np.clip(seqs[:, k, :], -1.0, 1.0)
        omega_max = 9.80665 * np.tan(np.radians(35.0)) / np.maximum(v, 8.0)
        omega = omega + min(dt / 2.0, 1.0) * (a[:, 0] * omega_max - omega)
        gamma_dot = gamma_dot + min(dt / 2.0, 1.0) * (
            a[:, 1] * np.radians(10.0) * np.maximum(0.35, v / 23.0) - gamma_dot
        )
        accel = accel + min(dt / 3.0, 1.0) * (a[:, 2] * 1.5 - accel)
        psi = psi + omega * dt
        gamma = np.clip(gamma + gamma_dot * dt, -np.radians(10.0), np.radians(10.0))
        v = np.clip(v + accel * dt, 17.0, 32.0)
        w = scan.wind_at(p)
        air = v[:, None] * np.stack(
            [np.cos(gamma) * np.cos(psi), np.cos(gamma) * np.sin(psi), np.sin(gamma)], axis=1
        )
        p_new = p + (air + w) * dt / 1000.0
        hz = scan.hazard_at(p_new)
        worst = np.maximum(worst, hz)
        accum += hz
        progress += np.linalg.norm(p_new - p, axis=1)
        action_energy += np.sum(a * a, axis=1)
        p = p_new
    return {
        "final": p,
        "worst_hazard": worst,
        "mean_hazard": accum / h,
        "progress": progress,
        "terrain": atmosphere.terrain_clearance(p),
        "action_energy": action_energy,
    }
