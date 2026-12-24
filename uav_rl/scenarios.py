"""Procedural scenario sampler with physically motivated parameter ranges."""
from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np

from .atmosphere import Atmosphere, AtmosphereParams


def _get_range(value, rng: np.random.Generator) -> float:
    if isinstance(value, (list, tuple)):
        return float(rng.uniform(float(value[0]), float(value[1])))
    return float(value)


def _lognormal(rng: np.random.Generator, median: float, sigma: float) -> float:
    return float(rng.lognormal(mean=math.log(max(median, 1e-6)), sigma=float(sigma)))


def sample_atmosphere(
    cfg: Dict[str, Any],
    split: str,
    seed: int,
    difficulty: float = 1.0,
    domain_randomization: bool = False,
) -> Atmosphere:
    """Sample one reproducible weather scenario.

    ``difficulty`` in [0, 1] is used only for the training split: it thins the
    on-route hazardous cells and softens LWC/EDR early in training (curriculum).
    ``domain_randomization`` further perturbs the training distribution (cloud
    morphology, LWC/EDR, shear/gust) so that the policy does not overfit the
    nominal sampler; evaluation always uses the nominal distribution.
    """
    rng = np.random.default_rng(int(seed))
    # Robustness/realtime reuse the in-distribution sampler but with their own
    # scenario-seed offsets, so their scenarios are disjoint from the test set.
    sc = cfg["scenario"].get(split, cfg["scenario"]["test_id"])
    drp = cfg["scenario"].get("dr", {})
    dr = bool(domain_randomization and split == "train")

    def _mul(key: str) -> float:
        r = drp.get(key, [1.0, 1.0])
        return float(rng.uniform(float(r[0]), float(r[1]))) if dr else 1.0

    lwc_mult = _mul("lwc_scale")
    edr_mult = _mul("edr_scale")
    shear_exp_mult = _mul("shear_exp_scale")
    shear_dir_mult = _mul("shear_dir_scale")
    gust_mult = _mul("gust_scale")
    radius_mult = _mul("radius_scale")
    cells_mult = _mul("n_cells_scale")

    diff = float(np.clip(difficulty, 0.0, 1.0))
    curriculum = split == "train" and diff < 1.0
    lwc_med = sc["lwc_median"] * (0.65 + 0.35 * diff) if curriculum else sc["lwc_median"]
    edr_med = sc["edr_median"] * (0.70 + 0.30 * diff) if curriculum else sc["edr_median"]
    lwc_med = float(lwc_med) * lwc_mult
    edr_med = float(edr_med) * edr_mult

    n_cells = int(rng.integers(int(sc["n_cells"][0]), int(sc["n_cells"][1]) + 1))
    if dr:
        n_cells = int(np.clip(round(n_cells * cells_mult), 3, 14))
    n_route = int(rng.integers(int(sc["route_cells"][0]), int(sc["route_cells"][1]) + 1))
    if curriculum:
        n_route = max(1, int(round(n_route * (0.35 + 0.65 * diff))))
    n_heat = int(rng.integers(int(sc["heat_cells"][0]), int(sc["heat_cells"][1]) + 1))

    centers = np.zeros((n_cells, 3))
    radii = np.zeros((n_cells, 3))
    lwc_peak = np.zeros(n_cells)
    edr_peak = np.zeros(n_cells)
    temp_anom = np.zeros(n_cells)
    circulation = np.zeros(n_cells)
    downdraft = np.zeros(n_cells)

    for i in range(n_cells):
        on_route = i < n_route
        if on_route:
            x = rng.uniform(4.5, 15.5)
            y = rng.uniform(-2.2, 2.2)
            z = rng.uniform(1.2, 3.1)
            rx = rng.uniform(0.45, 1.35)
            ry = rng.uniform(0.40, 1.15)
            rz = rng.uniform(0.28, 0.70)
        else:
            x = rng.uniform(2.0, 17.5)
            y = rng.uniform(-6.8, 6.8)
            z = rng.uniform(0.9, 3.9)
            rx = rng.uniform(0.60, 2.00)
            ry = rng.uniform(0.55, 1.80)
            rz = rng.uniform(0.30, 0.95)
        centers[i] = [x, y, z]
        radii[i] = [rx * radius_mult, ry * radius_mult, rz * radius_mult]
        lwc_peak[i] = np.clip(_lognormal(rng, lwc_med, sc["lwc_sigma"]), 0.25, 3.5)
        edr_peak[i] = np.clip(_lognormal(rng, edr_med * 2.2, sc["edr_sigma"]), 0.02, 0.70)
        temp_anom[i] = rng.uniform(-2.0, 2.0)
        circulation[i] = rng.uniform(-1.0, 1.0) * rng.uniform(0.0, 5.0)
        downdraft[i] = rng.uniform(0.0, 2.5)

    # Low-level warm plumes associated with high-temperature turbulence.
    heat_centers = np.zeros((n_heat, 3))
    heat_radii = np.zeros((n_heat, 3))
    heat_amp = np.zeros(n_heat)
    for j in range(n_heat):
        heat_centers[j] = [rng.uniform(5.0, 15.0), rng.uniform(-3.0, 3.0), rng.uniform(0.20, 0.55)]
        heat_radii[j] = [rng.uniform(0.7, 1.6), rng.uniform(0.6, 1.4), rng.uniform(0.25, 0.55)]
        heat_amp[j] = rng.uniform(10.0, 16.0)

    # Smooth terrain hills kept away from the nominal route (y = 0).
    n_hills = 4
    terrain_centers = np.zeros((n_hills, 2))
    terrain_radii = np.zeros((n_hills, 2))
    terrain_amp = np.zeros(n_hills)
    for i in range(n_hills):
        side = 1.0 if i % 2 == 0 else -1.0
        terrain_centers[i] = [rng.uniform(2.0, 17.0), side * rng.uniform(4.0, 7.0)]
        terrain_radii[i] = [rng.uniform(1.5, 3.5), rng.uniform(1.2, 2.8)]
        terrain_amp[i] = rng.uniform(0.12, 0.45)

    wind_ref = np.clip(_lognormal(rng, sc["wind_ref_median"], sc["wind_ref_sigma"]), 2.5, 20.0)
    wind_dir = rng.uniform(-math.pi, math.pi)
    shear_exp = rng.uniform(*sc["shear_exp"]) * shear_exp_mult
    shear_dir_gain = rng.uniform(*sc["shear_dir"]) * shear_dir_mult
    shear_amp = rng.uniform(3.0, 7.5)
    shear_z = rng.uniform(1.1, 3.2)
    shear_width = rng.uniform(0.12, 0.28)
    shear_dir = rng.uniform(-math.pi, math.pi)

    n_gust = 2
    gust_amp = np.array([rng.uniform(*sc["gust_amp"]) for _ in range(n_gust)]) * gust_mult
    wavelength = np.array([rng.uniform(1.5, 4.0) for _ in range(n_gust)])
    gust_k = np.stack(
        [
            (2 * math.pi / wavelength) * np.cos(rng.uniform(-math.pi, math.pi, size=n_gust)),
            (2 * math.pi / wavelength) * np.sin(rng.uniform(-math.pi, math.pi, size=n_gust)),
        ],
        axis=1,
    )
    gust_omega = np.array([2 * math.pi / rng.uniform(80.0, 240.0) for _ in range(n_gust)])
    gust_phase = rng.uniform(0.0, 2 * math.pi, size=n_gust)
    gust_dir = rng.uniform(-math.pi, math.pi, size=n_gust)

    t0 = 15.0 + rng.uniform(-3.0, 3.0)
    inv_amp = rng.uniform(0.0, 2.5)
    inv_z = rng.uniform(1.2, 2.8)
    edr_bg = np.clip(_lognormal(rng, edr_med * 0.7, 0.30), 0.03, 0.25)

    params = AtmosphereParams(
        n_cells=n_cells,
        lwc_peak=lwc_peak,
        edr_peak=edr_peak,
        temp_anom=temp_anom,
        circulation=circulation,
        downdraft=downdraft,
        centers=centers,
        radii=radii,
        heat_amp=heat_amp,
        heat_centers=heat_centers,
        heat_radii=heat_radii,
        terrain_centers=terrain_centers,
        terrain_radii=terrain_radii,
        terrain_amp=terrain_amp,
        terrain_base=0.02,
        wind_ref=wind_ref,
        wind_dir=wind_dir,
        shear_exp=shear_exp,
        shear_dir_gain=shear_dir_gain,
        shear_amp=shear_amp,
        shear_z=shear_z,
        shear_width=shear_width,
        shear_dir=shear_dir,
        gust_amp=gust_amp,
        gust_k=gust_k,
        gust_omega=gust_omega,
        gust_phase=gust_phase,
        gust_dir=gust_dir,
        t0=t0,
        lapse=6.5,
        inv_amp=inv_amp,
        inv_z=inv_z,
        edr_bg=edr_bg,
        scenario_id=f"{split}-{seed}" + ("-dr" if dr else ""),
    )
    return Atmosphere(params, np.random.default_rng(seed + 991))
