"""Deterministic seeding helpers and the Stage-A AgI release-scheduling pilot.

Two groups of utilities live here:

1. ``set_global_seed`` / ``make_rng`` -- deterministic seeding for the paper-1
   pipeline (unchanged).
2. The paper-2 Stage-A model: a receptor-oriented Gaussian puff transport model
   for AgI, a supercooled target-cloud receptor, wind-ensemble forecasts,
   release policies (geometric, overhead, sampling MPC) and an episode runner.
   Nothing in this section is imported by the paper-1 pipeline.

Transport model (reduced order, deliberately simple and auditable)
-------------------------------------------------------------------
A release of mass ``m`` at ``x0`` and time ``t0`` forms one Gaussian puff.  For
each ensemble member ``j`` the puff centre is advected with

    dx/dt = u(x, t) + [0, 0, w_up - w_s]

where ``u`` is the (perturbed) reduced-order atmospheric wind, ``w_up`` a mean
in-cloud updraft and ``w_s`` an effective settling velocity.  The puff
variances grow linearly in time,

    sigma_h^2(t) = sigma0_h^2 + 2 K_h (t - t0),   sigma_z^2 likewise,

with anisotropic eddy diffusivities ``K_h`` (horizontal) and ``K_z``
(vertical).  The normalised concentration at a receptor point ``y`` is

    c(y, t) = exp(-0.5 * [(dx^2 + dy^2)/sigma_h^2 + dz^2/sigma_z^2]).

The reported *receptor dose* is

    c_norm = eta * max_t c(y_c, t),

i.e. the largest fraction of the plume's peak concentration that reaches the
LWC-weighted centroid ``y_c`` of the supercooled target cloud, times the
activation efficiency ``eta``.  It is dimensionless and bounded by ``eta``; no
absolute precipitation amount is claimed.  The *coverage*,

    coverage = mean_{y in target} 1[c(y, t*) >= 0.1],

evaluated at the time ``t*`` of the peak receptor dose, is reported as a
secondary "how much of the cloud was reached" metric.  A centroid receptor
avoids the discretisation ceiling of a volumetric integral (the puff is smaller
than the receptor grid cells); the coverage term restores the volumetric
information.

Units: positions in km, velocities in m/s, time in s, LWC in g/m^3, T in degC.
"""
from __future__ import annotations

import math
import os
import random
import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .atmosphere import Atmosphere, AtmosphereParams
from .scenarios import sample_atmosphere
from .uav import UAVDynamics, UAVState


# --------------------------------------------------------------------------- #
# Deterministic seeding (paper 1)
# --------------------------------------------------------------------------- #
def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(int(seed))
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32 - 1))
    try:
        import torch

        torch.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def make_rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed))


# --------------------------------------------------------------------------- #
# Stage A: parameters and containers
# --------------------------------------------------------------------------- #
@dataclass
class TransportParams:
    """Physical parameters of the reduced-order AgI transport model."""

    K_h: float = 50.0          # m^2/s horizontal eddy diffusivity
    K_z: float = 20.0          # m^2/s vertical eddy diffusivity
    w_s: float = 0.02          # m/s effective settling velocity
    eta: float = 0.10          # activation efficiency (fraction of mass activated)
    sigma0_h: float = 120.0    # m, initial horizontal puff scale (post burn-out)
    sigma0_z: float = 60.0     # m, initial vertical puff scale
    updraft: float = 0.25      # m/s mean in-cloud updraft
    horizon_s: float = 900.0   # s, transport evaluation horizon after release
    dt_s: float = 10.0         # s, evaluation time step
    mass_kg: float = 0.20      # kg of seeding material per release (one flare)
    lwc_min: float = 0.80      # g/m^3, target-cloud LWC threshold
    temp_range: Tuple[float, float] = (-20.0, -4.0)  # degC, supercooled window
    receptor_dx: float = 0.40  # km
    receptor_dy: float = 0.40  # km
    receptor_dz: float = 0.30  # km
    receptor_margin: float = 1.10  # km, half-box margin around the target cell
    dose_threshold: float = 0.25   # success = c_norm >= dose_threshold * eta
    n_members: int = 8         # forecast ensemble size (reported)
    plan_members: int = 5      # ensemble size inside the MPC planner
    plan_dt_s: float = 20.0    # s, planner time step
    plan_stride_s: float = 15.0  # s, spacing of candidate release times

    @classmethod
    def from_cfg(cls, d: Dict[str, Any]) -> "TransportParams":
        out = cls()
        for key, value in (d or {}).items():
            if hasattr(out, key):
                setattr(out, key, value)
        out.temp_range = tuple(out.temp_range)  # type: ignore[assignment]
        return out


@dataclass
class TargetRegion:
    """Receptor grid: the supercooled cells of the target cloud."""

    cells: np.ndarray        # (N, 3) km
    volume_m3: np.ndarray    # (N,) m^3
    centroid: np.ndarray     # (3,) km, LWC-weighted
    mask_fraction: float     # fraction of the sampled box that is target cloud
    lwc_mean: float
    temp_mean: float


@dataclass
class SeedingScenario:
    """One seeding mission: atmosphere, target cloud, nominal flight route."""

    atm: Atmosphere
    target: TargetRegion
    lead_level: int
    lead_s: float
    route: np.ndarray                 # (T, 3) km, planned ground track
    route_t: np.ndarray               # (T,) s
    flight: Dict[str, np.ndarray]     # energy / hazard / clearance along route
    closest_idx: int                  # route index closest to the target centroid
    release_nominal_idx: int          # route index used to build the scenario
    updraft: float = 0.25             # m/s, scenario mean in-cloud updraft
    weather: Dict[str, float] = field(default_factory=dict)
    seed: int = 0                     # outer seed (grouping)
    episode: int = 0                  # episode index within the seed
    uid: int = 0                      # scenario-level seed (forecast ensemble)


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def _wrap(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def _append_cloud_cell(
    params: AtmosphereParams,
    center: Sequence[float],
    radii: Sequence[float],
    lwc_peak: float,
    edr_peak: float,
    temp_anom: float,
    circulation: float,
    downdraft: float,
) -> AtmosphereParams:
    return replace(
        params,
        n_cells=int(params.n_cells) + 1,
        centers=np.vstack([params.centers, np.asarray(center, dtype=np.float64)]),
        radii=np.vstack([params.radii, np.asarray(radii, dtype=np.float64)]),
        lwc_peak=np.append(params.lwc_peak, float(lwc_peak)),
        edr_peak=np.append(params.edr_peak, float(edr_peak)),
        temp_anom=np.append(params.temp_anom, float(temp_anom)),
        circulation=np.append(params.circulation, float(circulation)),
        downdraft=np.append(params.downdraft, float(downdraft)),
    )


def build_target_region(
    atm: Atmosphere,
    center: Sequence[float],
    params: TransportParams,
    radii: Optional[Sequence[float]] = None,
) -> TargetRegion:
    """Rasterise the supercooled part of the target cloud around ``center``.

    ``radii`` (the target cell's Gaussian scales) isolates the receptor from
    other sampled cloud cells that may overlap the sampling box.
    """
    c = np.asarray(center, dtype=np.float64)
    m = float(params.receptor_margin)
    xs = np.arange(c[0] - 2.0 * m, c[0] + 2.0 * m + 1e-9, params.receptor_dx)
    ys = np.arange(c[1] - 1.7 * m, c[1] + 1.7 * m + 1e-9, params.receptor_dy)
    zs = np.arange(max(c[2] - m, 0.2), c[2] + m + 1e-9, params.receptor_dz)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    lwc = atm.lwc(pts)
    temp = atm.temperature(pts)
    mask = (lwc >= params.lwc_min) & (temp >= params.temp_range[0]) & (temp <= params.temp_range[1])
    if radii is not None:
        rr = np.asarray(radii, dtype=np.float64) * 1.6
        ell = (
            ((pts[:, 0] - c[0]) / rr[0]) ** 2
            + ((pts[:, 1] - c[1]) / rr[1]) ** 2
            + ((pts[:, 2] - c[2]) / rr[2]) ** 2
        ) <= 1.0
        mask &= ell
    if int(np.sum(mask)) < 10:  # degenerate cloud: keep the wettest/coldest cells
        cold = np.clip(params.temp_range[1] - temp, 0.0, None)
        order = np.argsort(-(lwc * cold))[:50]
        mask = np.zeros(len(pts), dtype=bool)
        mask[order] = True
    cells = pts[mask]
    vol = (
        (params.receptor_dx * 1000.0)
        * (params.receptor_dy * 1000.0)
        * (params.receptor_dz * 1000.0)
    )
    w = np.maximum(lwc[mask], 1e-6)
    centroid = (cells * w[:, None]).sum(axis=0) / w.sum()
    return TargetRegion(
        cells=cells,
        volume_m3=np.full(len(cells), vol, dtype=np.float64),
        centroid=centroid,
        mask_fraction=float(len(cells) / max(len(pts), 1)),
        lwc_mean=float(np.mean(lwc[mask])),
        temp_mean=float(np.mean(temp[mask])),
    )


# --------------------------------------------------------------------------- #
# Flight route (shared by every route-based release policy)
# --------------------------------------------------------------------------- #
def _pursuit_action(state: UAVState, goal: np.ndarray, cruise: float = 23.0) -> np.ndarray:
    d = goal - state.p
    herr = _wrap(math.atan2(d[1], d[0]) - state.psi)
    hdist = max(math.hypot(d[0], d[1]), 1e-6)
    gamma_des = float(np.clip(math.atan2(d[2], hdist), -0.35, 0.35))
    return np.array(
        [
            float(np.clip(herr / 0.50, -1.0, 1.0)),
            float(np.clip((gamma_des - state.gamma) / 0.18, -1.0, 1.0)),
            float(np.clip((cruise - state.V) / 5.0, -1.0, 1.0)),
        ]
    )


def _track_action(
    state: UAVState,
    start: np.ndarray,
    goal: np.ndarray,
    wind_h: np.ndarray,
    cruise: float = 23.0,
    k_cross: float = 0.008,
) -> np.ndarray:
    """Wind-compensated straight-line tracker with cross-track feedback.

    Without the cross-track term the aircraft is simply blown sideways (there
    is no ground-track integrator in the 3-DOF model), which would make the
    nominal route drift with the wind and destroy the scenario geometry.
    """
    d = goal - start
    along = d / max(np.linalg.norm(d), 1e-9)
    right = np.array([-along[1], along[0]])
    cross = float(np.dot(state.p[:2] - start[:2], right))
    heading = math.atan2(along[1], along[0]) + math.atan2(-k_cross * cross * 1000.0, cruise)
    v_g = cruise * np.array([math.cos(heading), math.sin(heading)])
    v_air = v_g - wind_h[:2]
    v_air_norm = float(np.linalg.norm(v_air))
    psi_cmd = math.atan2(v_air[1], v_air[0])
    herr = _wrap(psi_cmd - state.psi)
    dz = goal[2] - state.p[2]
    hdist = max(np.linalg.norm(goal[:2] - state.p[:2]), 1e-6)
    gamma_des = float(np.clip(math.atan2(dz, hdist * 1.5), -0.35, 0.35))
    speed_cmd = float(np.clip(v_air_norm, 18.0, 31.0))
    return np.array(
        [
            float(np.clip(herr / 0.50, -1.0, 1.0)),
            float(np.clip((gamma_des - state.gamma) / 0.18, -1.0, 1.0)),
            float(np.clip((speed_cmd - state.V) / 5.0, -1.0, 1.0)),
        ]
    )


def fly_route(
    atm: Atmosphere,
    cfg: Dict[str, Any],
    start: Sequence[float],
    goal: Sequence[float],
    dt: float = 1.0,
    t_max: float = 850.0,
    stop_radius_km: float = 0.35,
    stop_dz: float = 0.25,
) -> Dict[str, np.ndarray]:
    """Integrate the reduced-order UAV along a wind-compensated route.

    The same route object feeds every route-based release policy, so the
    differences between methods come from *when* the agent is released, not
    from different flying.
    """
    dyn = UAVDynamics(cfg["uav"])
    goal = np.asarray(goal, dtype=np.float64)
    p0 = np.asarray(start, dtype=np.float64)
    psi0 = math.atan2(goal[1] - p0[1], goal[0] - p0[0])
    gamma0 = math.atan2(goal[2] - p0[2], max(np.linalg.norm(goal[:2] - p0[:2]), 1e-6))
    state = UAVState(
        p=p0.copy(),
        psi=psi0,
        gamma=float(np.clip(gamma0, -0.3, 0.3)),
        V=float(cfg["uav"]["v_cruise"]),
        energy_wh=float(cfg["uav"]["battery_kwh"]) * 1000.0,
        ice=0.0,
    )
    pos, ts, energy, hazard, clearance, power = [], [], [], [], [], []
    t = 0.0
    for _ in range(int(t_max / dt) + 1):
        comp = atm.hazard_components(state.p[None, :])
        wind = atm.wind(state.p[None, :], t)[0]
        pos.append(state.p.copy())
        ts.append(t)
        energy.append(state.energy_used_wh)
        hazard.append(float(comp["severity"][0]))
        clearance.append(float(atm.clearance(state.p[None, :])[0]))
        action = _track_action(state, p0, goal, wind, cruise=float(cfg["uav"]["v_cruise"]))
        state, info = dyn.step(
            state, action, wind, dt, float(comp["temperature"][0]), float(comp["icing"][0])
        )
        power.append(float(info["power_w"]))
        t += dt
        if np.linalg.norm(state.p[:2] - goal[:2]) < stop_radius_km and abs(state.p[2] - goal[2]) < stop_dz:
            break
    return {
        "pos": np.asarray(pos),
        "t": np.asarray(ts),
        "energy_wh": np.asarray(energy),
        "hazard": np.asarray(hazard),
        "clearance_km": np.asarray(clearance),
        "power_w": np.asarray(power),
    }


# --------------------------------------------------------------------------- #
# Scenario sampling
# --------------------------------------------------------------------------- #
def _advect_point(
    atm: Atmosphere,
    x0: Sequence[float],
    t0: float,
    duration: float,
    params: TransportParams,
    dt: float = 10.0,
    updraft: Optional[float] = None,
) -> np.ndarray:
    """Advect a passive point with the same physics as ``simulate_dose``."""
    w_up = float(params.updraft if updraft is None else updraft)
    pos = np.asarray(x0, dtype=np.float64).copy()
    n_steps = int(round(duration / dt))
    for k in range(max(n_steps, 0)):
        w = atm.wind(pos[None, :], float(t0) + k * dt)[0]
        pos = pos + w * dt / 1000.0
        pos[2] += (w_up - float(params.w_s)) * dt / 1000.0
    return pos


def sample_seeding_scenario(
    cfg: Dict[str, Any],
    seed: int,
    lead_level: int,
    params: TransportParams,
    scenario_index: int = 0,
) -> SeedingScenario:
    """Sample a winter-stratus seeding mission.

    The target cloud sits downwind of the nominal flight route, at a distance
    set by the requested lead time and the local wind, so that an upwind
    release exists inside the mission.  The cloud is a hazard cell
    (supercooled LWC), so releasing *inside* it violates the safety constraint:
    this is the operational reason for transport-aware release scheduling.
    """
    rng = np.random.default_rng(int(seed) * 100003 + int(scenario_index) * 997 + int(lead_level) * 17 + 7)
    atm0 = sample_atmosphere(cfg, "test_id", int(seed) * 1000 + int(scenario_index))

    # Winter-like, shallow-stratus environment.
    p = atm0.p
    p = replace(p, t0=float(rng.uniform(0.5, 3.0)))
    wind_dir = float(rng.uniform(math.radians(30.0), math.radians(150.0)))  # +x and +y
    p = replace(p, wind_dir=wind_dir, gust_amp=p.gust_amp * float(rng.uniform(0.6, 1.4)))
    atm0 = Atmosphere(p, np.random.default_rng(int(seed) + 991))

    # Nominal flight route without the target cell, then place the target at
    # the *predicted arrival point* of a plume released from a point on that
    # route.  The scenario is therefore solvable by construction (some release
    # on the route is near-optimal); the pilot then asks how well each policy
    # recovers that optimum.
    route0 = fly_route(atm0, cfg, start=cfg["domain"]["start"], goal=cfg["domain"]["goal"])
    i_nom = int(np.argmin(np.abs(route0["t"] - 0.40 * route0["t"][-1])))
    p_rel = route0["pos"][i_nom]
    t_rel = float(route0["t"][i_nom])
    lead = float(lead_level)
    updraft = float(rng.uniform(0.05, 0.45))
    arrival = _advect_point(atm0, p_rel, t_rel, lead, params, updraft=updraft)
    center = arrival.copy()
    center[0] += rng.normal(0.0, 0.10)
    center[1] += rng.normal(0.0, 0.10)
    center[2] = float(np.clip(center[2] + rng.normal(0.0, 0.03), 1.20, 2.50))

    # Keep the target inside the domain by shortening the effective fetch.
    lo = np.array([5.0, -6.5])
    hi = np.array([16.5, 6.5])
    scale = 1.0
    for k in range(2):
        if center[k] < lo[k]:
            scale = min(scale, max((lo[k] - p_rel[k]) / max(center[k] - p_rel[k], -1e-6), 0.0))
        if center[k] > hi[k]:
            scale = min(scale, max((hi[k] - p_rel[k]) / max(center[k] - p_rel[k], 1e-6), 0.0))
    if scale < 1.0:
        center[0] = p_rel[0] + (center[0] - p_rel[0]) * scale
        center[1] = p_rel[1] + (center[1] - p_rel[1]) * scale
    realized_lead = lead * scale

    radii = (
        float(rng.uniform(1.15, 1.45)),
        float(rng.uniform(0.95, 1.20)),
        float(rng.uniform(0.42, 0.58)),
    )
    # Make the whole target cell supercooled: set the temperature anomaly from
    # the cell's base so that T(base) = -5 degC.  Otherwise the warm cloud base
    # is masked out and the receptor centroid sits above the plume.
    z_base = center[2] - 1.6 * radii[2]
    temp_anom = -5.0 - (float(p.t0) - 6.5 * max(z_base, 0.2))
    p = _append_cloud_cell(
        p,
        center=center,
        radii=radii,
        lwc_peak=float(rng.uniform(1.6, 2.2)),
        edr_peak=float(rng.uniform(0.15, 0.30)),
        temp_anom=temp_anom,
        circulation=float(rng.normal(0.0, 0.8)),
        downdraft=float(rng.uniform(0.0, 0.4)),
    )
    atm = Atmosphere(p, np.random.default_rng(int(seed) * 1000 + int(scenario_index) + 991))
    target = build_target_region(atm, center, params, radii=radii)

    # Align the *receptor centroid* with the predicted arrival point (small
    # residual correction only; the cold-base construction above already makes
    # the centroid coincide with the cell centre).
    align_residual = float(np.linalg.norm(arrival - target.centroid))
    for _ in range(3):
        delta = arrival - target.centroid
        align_residual = float(np.linalg.norm(delta))
        if align_residual < 5e-4:
            break
        center = center + delta
        center[2] = float(np.clip(center[2], 0.90, 2.60))
        centers = p.centers.copy()
        centers[-1] = center
        p = replace(p, centers=centers)
        atm = Atmosphere(p, np.random.default_rng(int(seed) * 1000 + int(scenario_index) + 991))
        target = build_target_region(atm, center, params, radii=radii)

    flight = fly_route(atm, cfg, start=cfg["domain"]["start"], goal=cfg["domain"]["goal"])
    pos = flight["pos"]
    d_h = np.linalg.norm(pos[:, :2] - target.centroid[None, :2], axis=1)
    closest_idx = int(np.argmin(d_h))
    release_nominal_idx = int(np.argmin(np.linalg.norm(pos - p_rel[None, :], axis=1)))

    weather = {
        "wind_ref": float(p.wind_ref),
        "wind_dir_deg": float(np.degrees(p.wind_dir) % 360.0),
        "wind_release_u": float(atm0.wind(p_rel[None, :], t_rel)[0][0]),
        "wind_release_v": float(atm0.wind(p_rel[None, :], t_rel)[0][1]),
        "shear_exp": float(p.shear_exp),
        "shear_amp": float(p.shear_amp),
        "shear_z": float(p.shear_z),
        "gust_rms": float(np.sqrt(np.sum(p.gust_amp ** 2) / 2.0)),
        "edr_bg": float(p.edr_bg),
        "t0_c": float(p.t0),
        "target_x": float(center[0]),
        "target_y": float(center[1]),
        "target_z": float(center[2]),
        "target_lwc_mean": target.lwc_mean,
        "target_temp_mean": target.temp_mean,
        "target_cells": float(len(target.cells)),
        "nominal_release_t": t_rel,
        "realized_lead_s": realized_lead,
        "align_residual_km": align_residual,
        "updraft_ms": updraft,
        "route_duration_s": float(flight["t"][-1]),
        "route_energy_wh": float(flight["energy_wh"][-1]),
    }
    return SeedingScenario(
        atm=atm,
        target=target,
        lead_level=int(lead_level),
        lead_s=lead,
        route=pos,
        route_t=flight["t"],
        flight=flight,
        closest_idx=closest_idx,
        release_nominal_idx=release_nominal_idx,
        updraft=updraft,
        weather=weather,
        seed=int(seed),
        episode=int(scenario_index),
        uid=int(seed) * 1000 + int(scenario_index),
    )


# --------------------------------------------------------------------------- #
# Forecast ensemble
# --------------------------------------------------------------------------- #
def forecast_ensemble(
    atm: Atmosphere,
    sigma: float,
    seed: int,
    n_members: int,
) -> List[Atmosphere]:
    """Perturb wind speed / direction / shear to emulate a forecast ensemble.

    ``sigma`` is a relative error level; sigma=0 returns the perfect forecast,
    sigma=0.2/0.4 give roughly 6/11 deg direction error and 5/10 % speed error
    at an 8 m/s wind.  The perturbation is applied to the same reduced-order
    field the truth uses, so Stage A isolates wind *forecast* error and does not
    claim to represent structural model error.
    """
    if sigma <= 0.0:
        return [atm]
    rng = np.random.default_rng(int(seed) * 7919 + int(round(sigma * 1000)) + 3)
    members: List[Atmosphere] = []
    for k in range(int(n_members)):
        p = atm.p
        dir_err = float(rng.normal(0.0, 0.55 * sigma))       # rad
        spd_mult = float(np.exp(rng.normal(0.0, 0.25 * sigma)))
        shear_mult = float(np.exp(rng.normal(0.0, 0.30 * sigma)))
        q = replace(
            p,
            wind_ref=float(p.wind_ref) * spd_mult,
            wind_dir=float(p.wind_dir) + dir_err,
            shear_amp=float(p.shear_amp) * shear_mult,
            shear_dir=float(p.shear_dir) + 0.5 * dir_err,
            gust_phase=p.gust_phase + rng.normal(0.0, 0.5, size=len(p.gust_phase)),
        )
        members.append(Atmosphere(q, np.random.default_rng(int(seed) + 13 + k)))
    return members


# --------------------------------------------------------------------------- #
# Transport evaluation
# --------------------------------------------------------------------------- #
def _wind_multi(atm: Atmosphere, points: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Wind at R points with R different times."""
    out = np.empty_like(points)
    for i in range(points.shape[0]):
        out[i] = atm.wind(points[i : i + 1], float(times[i]))[0]
    return out


def simulate_dose(
    atms: Sequence[Atmosphere],
    target: TargetRegion,
    release_xyz: np.ndarray,
    release_t: np.ndarray,
    params: TransportParams,
    dt: Optional[float] = None,
    horizon: Optional[float] = None,
    updraft: Optional[float] = None,
    per_member: bool = False,
    drift: Optional[np.ndarray] = None,
    tau_s: Optional[float] = None,
    t_ref: Optional[float] = None,
    t_decay: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """Evaluate receptor dose for a batch of candidate releases.

    ``release_xyz`` is (R, 3) km and ``release_t`` is (R,) s.  All candidates
    are integrated simultaneously for every ensemble member.  Returns, per
    candidate, ``c_norm`` (eta-normalised receptor dose at the target
    centroid), ``coverage`` (fraction of target cells reached by >=10 % of the
    plume peak) and ``peak_time_s``.  With ``per_member=True`` the per-member
    doses (M, R) are returned as ``c_norm_members`` so that risk measures
    (CVaR, chance constraints) can be formed over the ensemble.
    """
    rel = np.atleast_2d(np.asarray(release_xyz, dtype=np.float64))
    rt = np.atleast_1d(np.asarray(release_t, dtype=np.float64)).astype(np.float64)
    n_rel = rel.shape[0]
    if len(rt) == 1 and n_rel > 1:
        rt = np.full(n_rel, float(rt[0]))
    dt = float(params.dt_s if dt is None else dt)
    horizon = float(params.horizon_s if horizon is None else horizon)
    w_up = float(params.updraft if updraft is None else updraft)
    n_steps = int(round(horizon / dt))
    n_mem = len(atms)

    pos = np.repeat(rel[None, :, :], n_mem, axis=0)           # (M, R, 3)
    cells = target.cells[None, None, :, :]                     # (1, 1, N, 3)
    centroid = target.centroid                                  # (3,)

    best_c = np.zeros(n_rel)
    best_cov = np.zeros(n_rel)
    best_t = np.zeros(n_rel)
    best_c_mem = np.zeros((n_mem, n_rel)) if per_member else None
    sig_h = float(params.sigma0_h)
    sig_z = float(params.sigma0_z)
    drift_v = None if drift is None else np.asarray(drift, dtype=np.float64).reshape(3)
    t_ref_v = 0.0 if t_ref is None else float(t_ref)
    t_dec_v = t_ref_v if t_decay is None else float(t_decay)
    for k in range(n_steps + 1):
        t_now = rt + k * dt
        wind = np.empty_like(pos)
        for m, atm in enumerate(atms):
            wind[m] = _wind_multi(atm, pos[m], t_now)
        sh = max(sig_h, 1e-3)
        sz = max(sig_z, 1e-3)
        # optional cloud evolution: drifting centroid + multiplicative survival
        if drift_v is None:
            cen = np.broadcast_to(centroid, (n_rel, 3))
            w_surv = np.ones(n_rel)
        else:
            dt_rel = (t_now - t_ref_v)[:, None]
            cen = centroid[None, :] + drift_v[None, :] * dt_rel
            if tau_s is None:
                w_surv = np.ones(n_rel)
            else:
                # mature cloud (s=1) until the earliest feasible arrival, decay after it
                age = np.clip(t_now - t_dec_v, 0.0, None)
                w_surv = np.exp(-age / max(float(tau_s), 1e-6))
        # (a) receptor dose at the LWC-weighted cloud centroid
        cx = (pos[:, :, 0] - cen[None, :, 0]) * 1000.0          # (M, R)
        cy = (pos[:, :, 1] - cen[None, :, 1]) * 1000.0
        cz = (pos[:, :, 2] - cen[None, :, 2]) * 1000.0
        md2 = (cx * cx + cy * cy) / (sh * sh) + (cz * cz) / (sz * sz)
        c_mem = np.exp(-0.5 * md2)                              # (M, R)
        c_centroid = c_mem.mean(axis=0) * w_surv                 # (R,)
        # (b) coverage of the target cloud at >=10 % of the plume peak
        if drift_v is None:
            cells_k = cells
        else:
            cells_k = cells + drift_v[None, None, None, :] * (t_now - t_ref_v)[None, :, None, None]
        dx = (pos[:, :, None, 0] - cells_k[..., 0]) * 1000.0     # (M, R, N)
        dy = (pos[:, :, None, 1] - cells_k[..., 1]) * 1000.0
        dz = (pos[:, :, None, 2] - cells_k[..., 2]) * 1000.0
        md2_cells = (dx * dx + dy * dy) / (sh * sh) + (dz * dz) / (sz * sz)
        cov = (np.exp(-0.5 * md2_cells) >= 0.10).mean(axis=2).mean(axis=0)  # (R,)
        upd = c_centroid > best_c
        best_c = np.where(upd, c_centroid, best_c)
        best_cov = np.where(upd, cov, best_cov)
        best_t = np.where(upd, float(k * dt), best_t)
        if per_member:
            upd_m = c_mem > best_c_mem
            best_c_mem = np.where(upd_m, c_mem, best_c_mem)
        if k == n_steps:
            break
        pos = pos + wind * dt / 1000.0
        pos[:, :, 2] += (w_up - float(params.w_s)) * dt / 1000.0
        sig_h = float(np.sqrt(params.sigma0_h**2 + 2.0 * params.K_h * (k + 1) * dt))
        sig_z = float(np.sqrt(params.sigma0_z**2 + 2.0 * params.K_z * (k + 1) * dt))
    out = {
        "c_norm": float(params.eta) * best_c,
        "coverage": best_cov,
        "peak_time_s": rt + best_t,
    }
    if per_member:
        out["c_norm_members"] = float(params.eta) * best_c_mem
    return out


# --------------------------------------------------------------------------- #
# Release policies
# --------------------------------------------------------------------------- #
def plan_candidate_indices(
    scn: SeedingScenario, params: TransportParams, start_idx: int = 0
) -> np.ndarray:
    stride = max(1, int(round(params.plan_stride_s)))
    idx = np.arange(max(0, int(start_idx)), len(scn.route), stride)
    idx = idx[idx < len(scn.route)]
    if len(idx) == 0:
        idx = np.array([len(scn.route) - 1])
    return idx


def mpc_release_index(
    scn: SeedingScenario,
    atms: Sequence[Atmosphere],
    params: TransportParams,
    start_idx: int = 0,
    horizon_s: Optional[float] = None,
) -> Tuple[int, float]:
    """Sampling MPC over candidate release times along the shared route."""
    idx = plan_candidate_indices(scn, params, start_idx=start_idx)
    dose = simulate_dose(
        atms,
        scn.target,
        scn.route[idx],
        scn.route_t[idx],
        params,
        dt=float(params.plan_dt_s),
        horizon=float(params.horizon_s if horizon_s is None else horizon_s),
        updraft=scn.updraft,
    )
    best = int(np.argmax(dose["c_norm"]))
    return int(idx[best]), float(dose["c_norm"][best])


def analytic_trigger_index(
    scn: SeedingScenario,
    atms: Sequence[Atmosphere],
    params: TransportParams,
    lookahead_s: float = 120.0,
) -> int:
    """Causal greedy trigger: release when no later release looks better.

    At each (strided) decision epoch the planner compares the expected dose of
    an immediate release with the best expected dose over the next
    ``lookahead_s`` seconds and releases as soon as the immediate release is
    competitive.  Only forecast information available at the decision time is
    used.
    """
    stride = max(1, int(round(params.plan_stride_s)))
    for i in range(0, len(scn.route) - 1, stride):
        j_end = int(np.searchsorted(scn.route_t, scn.route_t[i] + lookahead_s, side="right"))
        idx = np.arange(i, max(j_end, i + 1), stride)
        idx = idx[idx < len(scn.route)]
        dose = simulate_dose(
            atms,
            scn.target,
            scn.route[idx],
            scn.route_t[idx],
            params,
            dt=float(params.plan_dt_s),
            updraft=scn.updraft,
        )
        if int(np.argmax(dose["c_norm"])) == 0:
            return int(i)
    return int(len(scn.route) - 1)


def upwind_rule_index(
    scn: SeedingScenario,
    atms: Sequence[Atmosphere],
    stride_s: float = 15.0,
) -> int:
    """Classical targeting rule: release where a one-step advection hits target.

    This is the analytic rule used operationally (Rauber et al. 1988; Zhou &
    Zhu 2014): for each candidate release point, advect it by the local wind
    times the requested lead time and release at the candidate whose arrival is
    closest to the target centroid.  It uses the wind at the candidate point
    (not at an arbitrary reference height) but ignores diffusion, settling and
    dose maximisation -- i.e. it knows the wind but does not optimise the dose.
    """
    lead = float(scn.lead_s)
    stride = max(1, int(round(stride_s)))
    idx = np.arange(0, len(scn.route), stride)
    idx = idx[idx < len(scn.route)]
    best_idx = int(idx[0])
    best_dist = float("inf")
    centroid_xy = scn.target.centroid[:2]
    for i in idx:
        w = np.mean([a.wind(scn.route[i : i + 1], float(scn.route_t[i]))[0] for a in atms], axis=0)
        arrival = scn.route[i, :2] + w[:2] * lead / 1000.0
        dist = float(np.linalg.norm(arrival - centroid_xy))
        if dist < best_dist:
            best_dist = dist
            best_idx = int(i)
    return best_idx


METHODS = ("geo_nearest", "overhead", "upwind_rule", "analytic_trigger", "mpc_perfect", "mpc_forecast")


def _trajectory_metrics(
    flight: Dict[str, np.ndarray], release_idx: Optional[int]
) -> Dict[str, float]:
    hazard = flight["hazard"]
    clearance = flight["clearance_km"]
    upto = len(hazard) if release_idx is None else max(int(release_idx) + 1, 1)
    return {
        "intrusion_rate": float(np.mean(hazard[:upto] > 0.5)),
        "min_clearance_km": float(np.min(clearance[:upto])),
        "energy_wh": float(flight["energy_wh"][min(upto, len(flight["energy_wh"])) - 1]),
        "route_duration_s": float(flight["t"][upto - 1]),
    }


def run_seeding_episode(
    scn: SeedingScenario,
    method: str,
    params: TransportParams,
    sigma: float,
    cfg: Dict[str, Any],
    seed: int,
) -> Dict[str, Any]:
    """Run one seeding mission for one release policy."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method}")

    plan_atms = forecast_ensemble(scn.atm, sigma, seed, params.plan_members)

    t0_plan = time.perf_counter()
    if method == "geo_nearest":
        release_idx: Optional[int] = int(scn.closest_idx)
        flight = scn.flight
        rel_xyz = scn.route[release_idx]
        rel_t = float(scn.route_t[release_idx])
    elif method == "overhead":
        target_goal = scn.target.centroid.copy()
        flight = fly_route(
            scn.atm,
            cfg,
            start=cfg["domain"]["start"],
            goal=target_goal,
            stop_radius_km=0.09,
            stop_dz=0.06,
        )
        d3 = np.linalg.norm(flight["pos"] - target_goal[None, :], axis=1)
        release_idx_oh = int(np.argmin(d3))
        rel_xyz = flight["pos"][release_idx_oh]
        rel_t = float(flight["t"][release_idx_oh])
        release_idx = None  # metric: whole flown trajectory
    elif method == "upwind_rule":
        idx = upwind_rule_index(scn, plan_atms)
        release_idx = int(idx)
        flight = scn.flight
        rel_xyz = scn.route[release_idx]
        rel_t = float(scn.route_t[release_idx])
    elif method == "analytic_trigger":
        idx = analytic_trigger_index(scn, plan_atms, params)
        release_idx = int(idx)
        flight = scn.flight
        rel_xyz = scn.route[release_idx]
        rel_t = float(scn.route_t[release_idx])
    elif method == "mpc_perfect":
        idx, _ = mpc_release_index(scn, [scn.atm], params)
        release_idx = int(idx)
        flight = scn.flight
        rel_xyz = scn.route[release_idx]
        rel_t = float(scn.route_t[release_idx])
    else:  # mpc_forecast
        idx, _ = mpc_release_index(scn, plan_atms, params)
        release_idx = int(idx)
        flight = scn.flight
        rel_xyz = scn.route[release_idx]
        rel_t = float(scn.route_t[release_idx])
    plan_ms = 1000.0 * (time.perf_counter() - t0_plan)

    t0_eval = time.perf_counter()
    dose = simulate_dose(
        [scn.atm], scn.target, rel_xyz[None, :], np.array([rel_t]), params, updraft=scn.updraft
    )
    eval_ms = 1000.0 * (time.perf_counter() - t0_eval)

    traj = _trajectory_metrics(flight, release_idx)
    c_norm = float(dose["c_norm"][0])
    coverage = float(dose["coverage"][0])
    row: Dict[str, Any] = {
        "method": method,
        "sigma": float(sigma),
        "lead_level": int(scn.lead_level),
        "lead_s": float(scn.lead_s),
        "seed": int(scn.seed),
        "episode": int(scn.episode),
        "scenario_uid": int(scn.uid),
        "c_norm": c_norm,
        "coverage": coverage,
        "dose_eff_g": float(params.eta * params.mass_kg * c_norm * 1000.0),
        "deposition_efficiency": float(params.eta * c_norm),
        "success": float(c_norm >= params.dose_threshold * params.eta),
        "release_time_s": float(rel_t),
        "release_x_km": float(rel_xyz[0]),
        "release_y_km": float(rel_xyz[1]),
        "release_z_km": float(rel_xyz[2]),
        "arrival_time_s": float(dose["peak_time_s"][0]),
        "intrusion_rate": traj["intrusion_rate"],
        "min_clearance_km": traj["min_clearance_km"],
        "energy_wh": traj["energy_wh"],
        "route_duration_s": traj["route_duration_s"],
        "plan_ms": float(plan_ms),
        "eval_ms": float(eval_ms),
        "wind_ref": scn.weather["wind_ref"],
        "wind_dir_deg": scn.weather["wind_dir_deg"],
        "shear_amp": scn.weather["shear_amp"],
        "shear_exp": scn.weather["shear_exp"],
        "gust_rms": scn.weather["gust_rms"],
        "target_x": scn.weather["target_x"],
        "target_y": scn.weather["target_y"],
        "target_z": scn.weather["target_z"],
        "target_cells": int(len(scn.target.cells)),
        "scenario_id": scn.atm.p.scenario_id,
    }
    return row


# --------------------------------------------------------------------------- #
# Stage B: closed-loop, risk-sensitive release scheduling
# --------------------------------------------------------------------------- #
CL_METHODS = (
    "geo_nearest",
    "mpc_mean_open",
    "mpc_cvar_open",
    "mpc_mean_closed",
    "mpc_cvar_closed",
    "mpc_perfect",
)


@dataclass
class ClosedLoopParams:
    """Online wind estimator and risk-sensitive planner settings."""

    update_s: float = 60.0          # s, cadence of the on-board wind update
    cvar_beta: float = 0.20         # lower-tail level of the CVaR objective
    obs_speed_rel: float = 0.08     # relative speed noise, in-situ probe
    obs_speed_abs: float = 0.20     # m/s absolute speed noise
    obs_dir_deg: float = 5.0        # deg, direction noise, in-situ probe
    drift_speed_rel: float = 0.15   # relative speed noise, cloud-drift wind
    drift_speed_abs: float = 0.30   # m/s
    drift_dir_deg: float = 10.0     # deg
    prior_speed_rel: float = 0.25   # prior log-speed sd per unit forecast sigma
    prior_dir_deg: float = 31.5     # prior direction sd per unit sigma (deg)
    q_speed: float = 0.05           # random walk on the log-speed factor
    q_dir_deg: float = 1.5          # random walk on the direction offset
    rep_speed: float = 0.08         # representativeness error (gusts), log speed
    rep_dir_deg: float = 12.0       # representativeness error (gusts), direction
    obs_window: int = 4             # samples averaged per in-situ observation
    obs_window_dt: float = 20.0     # s, spacing of those samples

    @classmethod
    def from_cfg(cls, d: Optional[Dict[str, Any]]) -> "ClosedLoopParams":
        out = cls()
        for key, value in (d or {}).items():
            if hasattr(out, key):
                setattr(out, key, value)
        return out


def cvar_lower(values: np.ndarray, beta: float, axis: int = 0) -> np.ndarray:
    """Mean of the worst ``beta`` fraction along ``axis`` (lower-tail CVaR).

    For ``beta=0.2`` and 9 ensemble members this averages the two lowest doses,
    i.e. the risk the planner is asked to maximise.
    """
    x = np.asarray(values, dtype=np.float64)
    if beta >= 1.0:
        return x.mean(axis=axis)
    k = max(1, int(round(float(beta) * x.shape[axis])))
    return np.sort(x, axis=axis)[:k].mean(axis=axis)


def plan_release(
    scn: SeedingScenario,
    atms: Sequence[Atmosphere],
    params: TransportParams,
    risk: str = "mean",
    beta: float = 0.20,
    start_idx: int = 0,
    horizon_s: Optional[float] = None,
    dt: Optional[float] = None,
    drift: Optional[np.ndarray] = None,
    tau_s: Optional[float] = None,
    t_ref: Optional[float] = None,
    t_decay: Optional[float] = None,
) -> Tuple[int, float]:
    """Sampling planner over candidate release times along the route.

    ``risk='mean'`` maximises the ensemble-mean dose (the Stage-A objective);
    ``risk='cvar'`` maximises the lower-tail mean of the per-member doses, i.e.
    the CVaR_beta dose.  The planner integrates on ``dt`` (default: the
    evaluation step ``params.dt_s``) so that the objective and the reported
    metric see the same dose peak.
    """
    idx = plan_candidate_indices(scn, params, start_idx=start_idx)
    dose = simulate_dose(
        atms,
        scn.target,
        scn.route[idx],
        scn.route_t[idx],
        params,
        dt=float(params.dt_s if dt is None else dt),
        horizon=float(params.horizon_s if horizon_s is None else horizon_s),
        updraft=scn.updraft,
        per_member=True,
        drift=drift,
        tau_s=tau_s,
        t_ref=t_ref,
        t_decay=t_decay,
    )
    members = dose["c_norm_members"]                    # (M, R)
    obj = members.mean(axis=0) if risk == "mean" else cvar_lower(members, beta)
    best = int(np.argmax(obj))
    return int(idx[best]), float(obj[best])


class WindBiasEstimator:
    """Two-state Kalman filter for a global wind bias.

    State ``x = [log(speed_truth / speed_forecast), dir_truth - dir_forecast]``.
    The diagonal state covariance keeps the two scalar updates decoupled, which
    is sufficient here because both observation streams measure the states
    directly (``H = e_i``).  This is the "recursive least squares / simple
    Kalman" estimator asked for in the closed-loop brief; no AgI is observed.
    """

    def __init__(self, prior_speed: float, prior_dir_rad: float, q_speed: float, q_dir_rad: float):
        self.x = np.zeros(2, dtype=np.float64)
        self.P = np.array([float(prior_speed) ** 2, float(prior_dir_rad) ** 2], dtype=np.float64)
        self.q = np.array([float(q_speed) ** 2, float(q_dir_rad) ** 2], dtype=np.float64)

    def predict(self) -> None:
        self.P = self.P + self.q

    def update(self, z: np.ndarray, r: np.ndarray) -> None:
        gain = self.P / (self.P + r)
        self.x = self.x + gain * (np.asarray(z, dtype=np.float64) - self.x)
        self.P = (1.0 - gain) * self.P

    @property
    def log_speed(self) -> float:
        return float(self.x[0])

    @property
    def dir_offset(self) -> float:
        return float(self.x[1])


def apply_wind_bias(atm: Atmosphere, log_speed: float, dir_offset: float) -> Atmosphere:
    """Shift a forecast member by the estimated global wind bias."""
    scale = math.exp(float(log_speed))
    q = replace(
        atm.p,
        wind_ref=float(atm.p.wind_ref) * scale,
        wind_dir=float(atm.p.wind_dir) + float(dir_offset),
        shear_dir=float(atm.p.shear_dir) + float(dir_offset),
    )
    return Atmosphere(q, atm.rng)


def wind_observation(
    true_atm: Atmosphere,
    ref_wind: np.ndarray,
    points: np.ndarray,
    t: float,
    rng: np.random.Generator,
    speed_rel: float,
    speed_abs: float,
    dir_deg: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Noisy (log speed ratio, direction offset) observation w.r.t. a reference.

    ``ref_wind`` is the *forecast* wind at the same point and time; the filter
    therefore estimates the bias of the forecast, not the absolute wind.
    """
    w = true_atm.wind(points, t)[0]
    sp = float(np.hypot(w[0], w[1]))
    sp = sp * max(rng.normal(1.0, float(speed_rel)), 0.25) + rng.normal(0.0, float(speed_abs))
    di = math.atan2(w[1], w[0]) + rng.normal(0.0, math.radians(float(dir_deg)))
    sp_ref = max(float(np.hypot(ref_wind[0], ref_wind[1])), 0.30)
    z = np.array(
        [
            math.log(max(sp, 0.30) / sp_ref),
            _wrap(di - math.atan2(ref_wind[1], ref_wind[0])),
        ]
    )
    r = np.array(
        [
            float(speed_rel) ** 2 + (float(speed_abs) / sp_ref) ** 2,
            math.radians(float(dir_deg)) ** 2,
        ]
    )
    return z, r


def _ensemble_mean_wind(atms: Sequence[Atmosphere], points: np.ndarray, t: float) -> np.ndarray:
    return np.mean([a.wind(points, t)[0] for a in atms], axis=0)


def _wind_error(true_atm: Atmosphere, atms: Sequence[Atmosphere], point: np.ndarray, t: float) -> Tuple[float, float]:
    """Residual (log speed ratio, direction difference in deg) of an ensemble."""
    w_t = true_atm.wind(point[None, :], t)[0]
    w_f = _ensemble_mean_wind(atms, point[None, :], t)
    sp_t = max(float(np.hypot(w_t[0], w_t[1])), 0.30)
    sp_f = max(float(np.hypot(w_f[0], w_f[1])), 0.30)
    d = math.degrees(_wrap(math.atan2(w_t[1], w_t[0]) - math.atan2(w_f[1], w_f[0])))
    return math.log(sp_t / sp_f), float(d)


def run_closedloop_episode(
    scn: SeedingScenario,
    method: str,
    params: TransportParams,
    sigma: float,
    cfg: Dict[str, Any],
    seed: int,
    clp: Optional[ClosedLoopParams] = None,
) -> Dict[str, Any]:
    """Run one seeding mission with an open- or closed-loop release policy.

    ``mpc_*_open`` plans once at t=0 with the raw forecast ensemble and then
    flies that plan.  ``mpc_*_closed`` re-plans at every ``update_s`` tick with
    the wind bias estimated from the observations collected so far, and releases
    when the plan asks for a release inside the current decision interval.
    """
    if method not in CL_METHODS:
        raise ValueError(f"unknown method {method}")
    clp = ClosedLoopParams() if clp is None else clp

    plan_atms = forecast_ensemble(scn.atm, sigma, seed, params.plan_members)
    plan_s = 0.0
    n_plans = 0
    n_updates = 0
    plan_atms_eval: Optional[List[Atmosphere]] = None
    release_idx: int

    # Oracle release (perfect wind) -- also the common reference point at which
    # every method's residual wind bias is measured, so the estimator
    # diagnostics are comparable across methods.
    t_plan = time.perf_counter()
    oracle_idx, _ = plan_release(scn, [scn.atm], params, "mean")
    oracle_s = time.perf_counter() - t_plan
    ref_pt = np.asarray(scn.route[oracle_idx], dtype=np.float64)
    ref_t = float(scn.route_t[oracle_idx])

    if method == "geo_nearest":
        release_idx = int(scn.closest_idx)
    elif method == "mpc_perfect":
        release_idx = int(oracle_idx)
        plan_s += oracle_s
        n_plans = 1
    elif method in ("mpc_mean_open", "mpc_cvar_open"):
        risk = "mean" if method == "mpc_mean_open" else "cvar"
        t_plan = time.perf_counter()
        release_idx, _ = plan_release(scn, plan_atms, params, risk, clp.cvar_beta)
        plan_s += time.perf_counter() - t_plan
        n_plans = 1
    else:
        risk = "mean" if method == "mpc_mean_closed" else "cvar"
        rng = np.random.default_rng(int(seed) * 104729 + int(round(float(sigma) * 1000)) + 17)
        n_mem = max(len(plan_atms), 1)
        est = WindBiasEstimator(
            prior_speed=clp.prior_speed_rel * float(sigma) / math.sqrt(n_mem),
            prior_dir_rad=math.radians(clp.prior_dir_deg * float(sigma)) / math.sqrt(n_mem),
            q_speed=clp.q_speed,
            q_dir_rad=math.radians(clp.q_dir_deg),
        )
        release_idx = len(scn.route) - 1
        tick = 0.0
        t_end = float(scn.route_t[-1])
        while tick <= t_end + 1e-9:
            i_now = int(np.searchsorted(scn.route_t, tick, side="left"))
            i_now = min(max(i_now, 0), len(scn.route) - 1)
            # (1) in-situ wind: average the last `obs_window` samples so that
            # gust-phase error does not masquerade as a mean wind bias
            zs, rs = [], []
            for k in range(max(int(clp.obs_window), 1)):
                t_k = max(tick - float(clp.obs_window_dt) * k, 0.0)
                j = min(max(int(np.searchsorted(scn.route_t, t_k, side="left")), 0), len(scn.route) - 1)
                ref = _ensemble_mean_wind(plan_atms, scn.route[j][None, :], t_k)
                z, r = wind_observation(
                    scn.atm, ref, scn.route[j][None, :], t_k, rng,
                    clp.obs_speed_rel, clp.obs_speed_abs, clp.obs_dir_deg,
                )
                zs.append(z)
                rs.append(r)
            z_bar = np.mean(zs, axis=0)
            r_bar = np.mean(rs, axis=0) / float(len(zs))
            r_bar = r_bar + np.array([float(clp.rep_speed) ** 2, math.radians(float(clp.rep_dir_deg)) ** 2])
            est.predict()
            est.update(z_bar, r_bar)
            n_updates += 1
            # (2) cloud-drift wind at the target-cloud altitude
            ref_cloud = _ensemble_mean_wind(plan_atms, scn.target.centroid[None, :], tick)
            zc, rc = wind_observation(
                scn.atm, ref_cloud, scn.target.centroid[None, :], tick, rng,
                clp.drift_speed_rel, clp.drift_speed_abs, clp.drift_dir_deg,
            )
            rc = rc + np.array([float(clp.rep_speed) ** 2, math.radians(float(clp.rep_dir_deg)) ** 2])
            est.update(zc, rc)
            atms = [apply_wind_bias(m, est.log_speed, est.dir_offset) for m in plan_atms]
            t_plan = time.perf_counter()
            cand, _ = plan_release(scn, atms, params, risk, clp.cvar_beta, start_idx=i_now)
            plan_s += time.perf_counter() - t_plan
            n_plans += 1
            release_idx = int(cand)
            if float(scn.route_t[release_idx]) <= tick + float(clp.update_s) + 1e-6:
                break
            tick += float(clp.update_s)
        plan_atms_eval = [apply_wind_bias(m, est.log_speed, est.dir_offset) for m in plan_atms]

    rel_xyz = np.asarray(scn.route[release_idx], dtype=np.float64)
    rel_t = float(scn.route_t[release_idx])

    t_eval = time.perf_counter()
    dose = simulate_dose(
        [scn.atm], scn.target, rel_xyz[None, :], np.array([rel_t]), params, updraft=scn.updraft
    )
    eval_ms = 1000.0 * (time.perf_counter() - t_eval)
    traj = _trajectory_metrics(scn.flight, int(release_idx))

    # Residual forecast bias of the (possibly updated) ensemble at the common
    # reference point (the perfect-wind release), not at each method's own
    # release point, so the numbers are comparable across methods.
    if method == "mpc_perfect":
        est_atms: Sequence[Atmosphere] = [scn.atm]
    else:
        est_atms = plan_atms_eval if method.endswith("_closed") else plan_atms
    sp_err, dir_err = _wind_error(scn.atm, est_atms, ref_pt, ref_t)

    c_norm = float(dose["c_norm"][0])
    return {
        "method": method,
        "sigma": float(sigma),
        "lead_level": int(scn.lead_level),
        "lead_s": float(scn.lead_s),
        "seed": int(scn.seed),
        "episode": int(scn.episode),
        "scenario_uid": int(scn.uid),
        "c_norm": c_norm,
        "coverage": float(dose["coverage"][0]),
        "deposition_efficiency": float(params.eta * c_norm),
        "success": float(c_norm >= params.dose_threshold * params.eta),
        "release_time_s": rel_t,
        "release_x_km": float(rel_xyz[0]),
        "release_y_km": float(rel_xyz[1]),
        "release_z_km": float(rel_xyz[2]),
        "intrusion_rate": traj["intrusion_rate"],
        "min_clearance_km": traj["min_clearance_km"],
        "energy_wh": traj["energy_wh"],
        "route_duration_s": traj["route_duration_s"],
        "n_plans": int(n_plans),
        "n_updates": int(n_updates),
        "plan_ms_total": 1000.0 * plan_s,
        "plan_ms": 1000.0 * plan_s / max(n_plans, 1),
        "eval_ms": float(eval_ms),
        "latency_ms": 1000.0 * plan_s / max(n_plans, 1),
        "bias_speed_err": float(sp_err),
        "bias_dir_err_deg": float(dir_err),
        "wind_ref": scn.weather["wind_ref"],
        "wind_dir_deg": scn.weather["wind_dir_deg"],
        "shear_amp": scn.weather["shear_amp"],
        "shear_exp": scn.weather["shear_exp"],
        "gust_rms": scn.weather["gust_rms"],
        "target_x": scn.weather["target_x"],
        "target_y": scn.weather["target_y"],
        "target_z": scn.weather["target_z"],
        "target_cells": int(len(scn.target.cells)),
        "scenario_id": scn.atm.p.scenario_id,
    }


# --------------------------------------------------------------------------- #
# Stage D: target-cloud survival / drift (minimal dynamic cloud)
# --------------------------------------------------------------------------- #
SURVIVAL_METHODS = ("geo_nearest", "mpc_static", "mpc_dynamic", "oracle_dynamic")


@dataclass
class SurvivalParams:
    """Multiplicative survival factor and centroid drift of the target cloud.

    The reference time ``t_ref`` is the **arrival time of the scenario's nominal
    release** (where the target was built), so the design alignment stays
    feasible.  Up to ``t_ref`` the cloud is mature (s=1); afterwards
    ``s(t) = exp(-(t - t_ref)/tau_s)`` scales the LWC weight.  The centroid is
    advected along the wind at ``drift_ms`` from its position at ``t_ref``,
    representing differential advection between the release level and the cloud
    layer (sign alternates between scenarios).
    """

    tau_s: float = 600.0
    drift_ms: float = 0.0
    cross_wind: bool = False

    @classmethod
    def from_cfg(cls, d: Optional[Dict[str, Any]]) -> "SurvivalParams":
        out = cls()
        for key, value in (d or {}).items():
            if hasattr(out, key):
                setattr(out, key, value)
        return out


def survival_setup(
    scn: SeedingScenario, params: TransportParams, sp: SurvivalParams
) -> Tuple[float, np.ndarray, float]:
    """Drift origin, drift vector (km/s) and decay clock for one scenario.

    The drift origin is the arrival time of the nominal release (where the
    target was built), so the designed alignment stays feasible; the decay
    clock is the earliest feasible arrival, so ``s=1`` is attainable and late
    arrivals pay the decay.
    """
    i_nom = int(scn.release_nominal_idx)
    base = simulate_dose(
        [scn.atm],
        scn.target,
        scn.route[i_nom][None, :],
        np.array([float(scn.route_t[i_nom])]),
        params,
        updraft=scn.updraft,
    )
    t_ref = float(scn.route_t[i_nom]) + float(base["peak_time_s"][0])
    idx = plan_candidate_indices(scn, params)
    i0 = int(idx[0]) if len(idx) else i_nom
    first = simulate_dose(
        [scn.atm],
        scn.target,
        scn.route[i0][None, :],
        np.array([float(scn.route_t[i0])]),
        params,
        updraft=scn.updraft,
    )
    t_decay = float(scn.route_t[i0]) + float(first["peak_time_s"][0])
    sign = 1.0 if (int(scn.uid) % 2 == 0) else -1.0
    if bool(sp.cross_wind):
        ang = math.radians(float(scn.weather["wind_dir_deg"]) + 90.0 * sign)
    else:
        ang = math.radians(float(scn.weather["wind_dir_deg"]) + (0.0 if sign > 0 else 180.0))
    v = float(sp.drift_ms) / 1000.0                          # km/s
    drift = np.array([v * math.cos(ang), v * math.sin(ang), 0.0], dtype=np.float64)
    return t_ref, drift, t_decay


def run_survival_episode(
    scn: SeedingScenario,
    method: str,
    params: TransportParams,
    sigma: float,
    cfg: Dict[str, Any],
    seed: int,
    sp: Optional[SurvivalParams] = None,
) -> Dict[str, Any]:
    """One release under a decaying / drifting target cloud.

    ``mpc_static`` plans on the frozen target (the Stage-A assumption), while
    ``mpc_dynamic`` knows ``tau`` and the drift.  Both are scored on the true
    evolving target.  ``oracle_dynamic`` uses the true wind as well, and its
    release time is the reference for the timing error of the other methods.
    """
    if method not in SURVIVAL_METHODS:
        raise ValueError(f"unknown method {method}")
    sp = SurvivalParams() if sp is None else sp
    t_ref, drift, t_decay = survival_setup(scn, params, sp)

    t0 = time.perf_counter()
    idx_or, _ = plan_release(
        scn, [scn.atm], params, "mean", drift=drift, tau_s=sp.tau_s, t_ref=t_ref, t_decay=t_decay
    )
    plan_s = time.perf_counter() - t0

    atms: Sequence[Atmosphere] = forecast_ensemble(scn.atm, sigma, scn.uid, params.plan_members)
    if method == "geo_nearest":
        idx = int(scn.closest_idx)
    elif method == "oracle_dynamic":
        idx = int(idx_or)
    elif method == "mpc_static":
        t1 = time.perf_counter()
        idx, _ = plan_release(scn, atms, params, "mean")
        plan_s += time.perf_counter() - t1
    else:
        t1 = time.perf_counter()
        idx, _ = plan_release(
            scn, atms, params, "mean", drift=drift, tau_s=sp.tau_s, t_ref=t_ref, t_decay=t_decay
        )
        plan_s += time.perf_counter() - t1

    pos = scn.route[idx][None, :]
    t_rel = np.array([float(scn.route_t[idx])])
    dyn = simulate_dose(
        [scn.atm], scn.target, pos, t_rel, params, updraft=scn.updraft,
        drift=drift, tau_s=sp.tau_s, t_ref=t_ref, t_decay=t_decay,
    )
    frozen = simulate_dose([scn.atm], scn.target, pos, t_rel, params, updraft=scn.updraft)
    dose = float(dyn["c_norm"][0])
    frozen_dose = float(frozen["c_norm"][0])
    waste = 1.0 - dose / frozen_dose if frozen_dose > 1e-9 else (1.0 if dose < 1e-9 else 0.0)
    traj = _trajectory_metrics(scn.flight, int(idx))
    return {
        "method": method,
        "sigma": float(sigma),
        "tau_s": float(sp.tau_s),
        "drift_ms": float(sp.drift_ms),
        "lead_level": int(scn.lead_level),
        "lead_s": float(scn.lead_s),
        "seed": int(scn.seed),
        "episode": int(scn.episode),
        "scenario_uid": int(scn.uid),
        "dose": dose,
        "frozen_dose": frozen_dose,
        "waste": float(np.clip(waste, 0.0, 1.0)),
        "success": float(dose >= params.dose_threshold * params.eta),
        "timing_err_s": float(abs(float(scn.route_t[idx]) - float(scn.route_t[idx_or]))),
        "release_time_s": float(scn.route_t[idx]),
        "release_x_km": float(scn.route[idx][0]),
        "release_y_km": float(scn.route[idx][1]),
        "release_z_km": float(scn.route[idx][2]),
        "intrusion_rate": traj["intrusion_rate"],
        "min_clearance_km": traj["min_clearance_km"],
        "energy_wh": traj["energy_wh"],
        "plan_ms": 1000.0 * plan_s,
        "wind_ref": scn.weather["wind_ref"],
        "wind_dir_deg": scn.weather["wind_dir_deg"],
        "shear_amp": scn.weather["shear_amp"],
        "shear_exp": scn.weather["shear_exp"],
        "gust_rms": scn.weather["gust_rms"],
        "target_x": scn.weather["target_x"],
        "target_y": scn.weather["target_y"],
        "target_z": scn.weather["target_z"],
        "scenario_id": scn.atm.p.scenario_id,
    }


# --------------------------------------------------------------------------- #
# Stage C: multiple releases under a time-varying wind bias
# --------------------------------------------------------------------------- #
MULTI_METHODS = ("single_geo", "equal_split", "mpc_mean", "mpc_cvar", "mpc_perfect_cvar")


@dataclass
class MultiReleaseParams:
    """Release windows, mass grid and the time-varying wind-error model."""

    windows_s: Tuple[float, ...] = (0.0, 120.0, 240.0)
    mass_grid: Tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.00)
    budget: float = 1.0             # total mass, in release-mass units
    ou_tau_s: float = 120.0         # correlation time of the wind bias
    ou_sd_rel: float = 0.35         # per-component sd per unit sigma * wind_ref
    ou_dt_s: float = 10.0           # sampling step of the bias path
    plan_members: int = 9           # ensemble members for the allocation
    cvar_beta: float = 0.20

    @classmethod
    def from_cfg(cls, d: Optional[Dict[str, Any]]) -> "MultiReleaseParams":
        out = cls()
        for key, value in (d or {}).items():
            if hasattr(out, key):
                setattr(out, key, value)
        out.windows_s = tuple(float(v) for v in out.windows_s)      # type: ignore[assignment]
        out.mass_grid = tuple(float(v) for v in out.mass_grid)      # type: ignore[assignment]
        return out


class BiasedWind:
    """A base atmosphere plus a time-varying horizontal wind bias.

    Only ``wind`` is overridden; everything else (LWC, temperature, hazard
    fields) is delegated to the base atmosphere, because the bias model is a
    pure wind-error process on top of the same reduced-order field.
    """

    def __init__(self, atm: Atmosphere, times: np.ndarray, bias: np.ndarray):
        self.atm = atm
        self.times = np.asarray(times, dtype=np.float64)
        self.bias = np.asarray(bias, dtype=np.float64)      # (T, 3)

    def wind(self, points: np.ndarray, t: Optional[float] = None) -> np.ndarray:
        tt = self.atm.t if t is None else float(t)
        b = np.array(
            [np.interp(tt, self.times, self.bias[:, k]) for k in range(self.bias.shape[1])]
        )
        return self.atm.wind(points, tt) + b[None, :]

    def __getattr__(self, name: str) -> Any:                # pragma: no cover
        return getattr(self.atm, name)


def sample_ou_bias(
    rng: np.random.Generator,
    times: Sequence[float],
    tau: float,
    sd: float,
    start: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Sample a 3-D Ornstein--Uhlenbeck wind bias on a time grid.

    ``start=None`` draws a stationary initial value; otherwise the path starts
    exactly at ``start`` (used for the perfect nowcast at a release window).
    Only the horizontal components carry variance.
    """
    tt = np.asarray(times, dtype=np.float64)
    n = len(tt)
    bias = np.zeros((n, 3), dtype=np.float64)
    if start is None:
        bias[0, :2] = rng.normal(0.0, sd, size=2)
    else:
        bias[0, :] = np.asarray(start, dtype=np.float64)
    for k in range(1, n):
        rho = math.exp(-(tt[k] - tt[k - 1]) / max(float(tau), 1e-6))
        q = float(sd) * math.sqrt(max(1.0 - rho * rho, 1e-12))
        bias[k, :2] = rho * bias[k - 1, :2] + q * rng.normal(size=2)
    return bias


def multirelease_allocations(budget: float, grid: Sequence[float], n: int) -> np.ndarray:
    """All mass splits over ``n`` windows drawn from ``grid`` with sum <= budget."""
    g = sorted({float(v) for v in grid})
    out: List[List[float]] = []

    def rec(i: int, rem: float, cur: List[float]) -> None:
        if i == n - 1:
            for v in g:
                if v <= rem + 1e-9:
                    out.append(cur + [v])
            return
        for v in g:
            if v <= rem + 1e-9:
                rec(i + 1, rem - v, cur + [v])

    rec(0, float(budget), [])
    return np.array(out, dtype=np.float64)


def choose_allocation(
    member_doses: np.ndarray, allocs: np.ndarray, risk: str = "mean", beta: float = 0.20
) -> Tuple[np.ndarray, float]:
    """Pick the mass split maximising the mean or the CVaR_beta total dose."""
    total = member_doses @ allocs.T                      # (M, A)
    obj = total.mean(axis=0) if risk == "mean" else cvar_lower(total, beta, axis=0)
    j = int(np.argmax(obj))
    return allocs[j], float(obj[j])


def run_multirelease_episode(
    scn: SeedingScenario,
    method: str,
    params: TransportParams,
    sigma: float,
    cfg: Dict[str, Any],
    seed: int,
    mrp: Optional[MultiReleaseParams] = None,
) -> Dict[str, Any]:
    """Run one multi-release mission.

    The truth carries a time-varying OU wind bias (correlation time
    ``ou_tau_s``), so the three release windows face *different* error
    realisations: this is what makes mass splitting a hedge rather than pure
    dilution.  The planner re-issues its ensemble at every window from a
    perfect nowcast of the current bias, so the sequential step carries
    information (the future evolution stays uncertain).
    """
    if method not in MULTI_METHODS:
        raise ValueError(f"unknown method {method}")
    mrp = MultiReleaseParams() if mrp is None else mrp

    rng = np.random.default_rng(int(seed) * 2654435761 + int(round(float(sigma) * 1000)) + 11)
    t_max = float(scn.route_t[-1]) + float(params.horizon_s)
    times = np.arange(0.0, t_max + mrp.ou_dt_s, mrp.ou_dt_s)
    v_ref = max(float(scn.atm.p.wind_ref), 2.0)
    sd = float(mrp.ou_sd_rel) * float(sigma) * v_ref
    truth_bias = sample_ou_bias(rng, times, mrp.ou_tau_s, sd)
    truth = BiasedWind(scn.atm, times, truth_bias)

    idxs = [int(np.argmin(np.abs(scn.route_t - float(w)))) for w in mrp.windows_s]
    idxs = sorted(set(idxs))
    n_win = len(idxs)
    masses = np.zeros(n_win, dtype=np.float64)
    plan_s = 0.0
    n_plans = 0

    if method == "single_geo":
        idxs = [int(scn.closest_idx)]
        n_win = 1
        masses = np.array([float(mrp.budget)])
    elif method == "equal_split":
        masses = np.full(n_win, float(mrp.budget) / n_win)
    else:
        risk = "cvar" if method == "mpc_cvar" else "mean"
        remaining = float(mrp.budget)
        for i in range(n_win):
            sub = idxs[i:]
            t_i = float(scn.route_t[idxs[i]])
            if method == "mpc_perfect_cvar":
                atms: Sequence[Any] = [truth]
            else:
                b_now = np.array([np.interp(t_i, times, truth_bias[:, k]) for k in range(3)])
                sub_times = np.arange(t_i, times[-1] + 1e-9, mrp.ou_dt_s)
                atms = [
                    BiasedWind(
                        scn.atm,
                        sub_times,
                        sample_ou_bias(
                            np.random.default_rng(
                                int(seed) * 7919 + int(round(float(sigma) * 1000)) + 101 * i + j
                            ),
                            sub_times,
                            mrp.ou_tau_s,
                            sd,
                            start=b_now,
                        ),
                    )
                    for j in range(int(mrp.plan_members))
                ]
            t_plan = time.perf_counter()
            dose = simulate_dose(
                atms,
                scn.target,
                scn.route[sub],
                scn.route_t[sub],
                params,
                dt=float(params.dt_s),
                horizon=float(params.horizon_s),
                updraft=scn.updraft,
                per_member=True,
            )
            allocs = multirelease_allocations(remaining, mrp.mass_grid, len(sub))
            alloc, _ = choose_allocation(dose["c_norm_members"], allocs, risk, mrp.cvar_beta)
            plan_s += time.perf_counter() - t_plan
            n_plans += 1
            masses[i] = float(alloc[0])
            remaining = max(remaining - float(alloc[0]), 0.0)

    active = [i for i in range(len(idxs)) if masses[i] > 1e-9]
    if active:
        dose_true = simulate_dose(
            [truth],
            scn.target,
            scn.route[[idxs[i] for i in active]],
            scn.route_t[[idxs[i] for i in active]],
            params,
            updraft=scn.updraft,
        )
        total = float(np.sum(masses[active] * dose_true["c_norm"]))
        coverage = float(np.sum(masses[active] * dose_true["coverage"]))
    else:
        total, coverage = 0.0, 0.0

    last_idx = int(max(idxs[i] for i in active)) if active else int(scn.closest_idx)
    traj = _trajectory_metrics(scn.flight, last_idx)
    return {
        "method": method,
        "sigma": float(sigma),
        "lead_level": int(scn.lead_level),
        "lead_s": float(scn.lead_s),
        "seed": int(scn.seed),
        "episode": int(scn.episode),
        "scenario_uid": int(scn.uid),
        "total_dose": total,
        "success": float(total >= params.dose_threshold * params.eta),
        "deposition_efficiency": float(params.eta * total),
        "coverage": coverage,
        "mass_0": float(masses[0]) if len(masses) > 0 else 0.0,
        "mass_1": float(masses[1]) if len(masses) > 1 else 0.0,
        "mass_2": float(masses[2]) if len(masses) > 2 else 0.0,
        "n_releases": int(np.sum(masses > 1e-9)),
        "release_time_s": float(np.mean([scn.route_t[idxs[i]] for i in active])) if active else 0.0,
        "last_release_time_s": float(scn.route_t[last_idx]),
        "intrusion_rate": traj["intrusion_rate"],
        "min_clearance_km": traj["min_clearance_km"],
        "energy_wh": traj["energy_wh"],
        "n_plans": int(n_plans),
        "plan_ms": 1000.0 * plan_s / max(n_plans, 1),
        "plan_ms_total": 1000.0 * plan_s,
        "ou_sd_ms": float(sd),
        "wind_ref": scn.weather["wind_ref"],
        "wind_dir_deg": scn.weather["wind_dir_deg"],
        "shear_amp": scn.weather["shear_amp"],
        "gust_rms": scn.weather["gust_rms"],
        "target_x": scn.weather["target_x"],
        "target_y": scn.weather["target_y"],
        "target_z": scn.weather["target_z"],
        "scenario_id": scn.atm.p.scenario_id,
    }
