"""Three-dimensional, procedurally generated atmospheric environment.

The model is deliberately reduced-order but physically interpretable:
  * Gaussian cloud cells with liquid water content (LWC), supercooled icing
    potential, eddy-dissipation-rate (EDR) turbulence and circulation;
  * a power-law boundary-layer wind plus a shallow shear layer, travelling
    gusts and an Ornstein--Uhlenbeck turbulence component;
  * ISA-like temperature with inversions and warm low-level plumes;
  * smooth procedural terrain.

All quantities are in SI-like engineering units used by the simulator:
positions in km, wind in m/s, LWC in g/m^3, EDR in m^(2/3)/s, temperature in degC.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np


@dataclass
class AtmosphereParams:
    n_cells: int
    lwc_peak: np.ndarray
    edr_peak: np.ndarray
    temp_anom: np.ndarray
    circulation: np.ndarray
    downdraft: np.ndarray
    centers: np.ndarray
    radii: np.ndarray
    heat_amp: np.ndarray
    heat_centers: np.ndarray
    heat_radii: np.ndarray
    terrain_centers: np.ndarray
    terrain_radii: np.ndarray
    terrain_amp: np.ndarray
    terrain_base: float
    wind_ref: float
    wind_dir: float
    shear_exp: float
    shear_dir_gain: float
    shear_amp: float
    shear_z: float
    shear_width: float
    shear_dir: float
    gust_amp: np.ndarray
    gust_k: np.ndarray
    gust_omega: np.ndarray
    gust_phase: np.ndarray
    gust_dir: np.ndarray
    t0: float
    lapse: float
    inv_amp: float
    inv_z: float
    edr_bg: float
    scenario_id: str = ""


class Atmosphere:
    """Vectorised atmospheric field queried at arbitrary 3-D points."""

    def __init__(self, params: AtmosphereParams, rng: np.random.Generator):
        self.p = params
        self.rng = rng
        self.turb = np.zeros(3, dtype=np.float64)
        self.t = 0.0

    # ------------------------------------------------------------------ #
    # Primitive fields
    # ------------------------------------------------------------------ #
    def terrain_height(self, points: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(points)
        x, y = pts[:, 0], pts[:, 1]
        h = np.full(x.shape, self.p.terrain_base, dtype=np.float64)
        for c, r, a in zip(self.p.terrain_centers, self.p.terrain_radii, self.p.terrain_amp):
            dx = (x - c[0]) / r[0]
            dy = (y - c[1]) / r[1]
            h += a * np.exp(-0.5 * (dx * dx + dy * dy))
        return h

    def _cell_gaussian(self, points: np.ndarray, centers: np.ndarray, radii: np.ndarray) -> np.ndarray:
        """Return (N, K) Gaussian weights for K cells."""
        pts = np.atleast_2d(points)
        d = (pts[:, None, :] - centers[None, :, :]) / radii[None, :, :]
        return np.exp(-0.5 * np.sum(d * d, axis=-1))

    def lwc(self, points: np.ndarray) -> np.ndarray:
        g = self._cell_gaussian(points, self.p.centers, self.p.radii)
        return 0.04 + g @ self.p.lwc_peak

    def temperature(self, points: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(points)
        z = pts[:, 2]
        t = self.p.t0 - self.p.lapse * z
        t = t + self.p.inv_amp * np.exp(-0.5 * ((z - self.p.inv_z) / 0.25) ** 2)
        g = self._cell_gaussian(pts, self.p.centers, self.p.radii)
        t = t + g @ self.p.temp_anom
        if len(self.p.heat_centers):
            gh = self._cell_gaussian(pts, self.p.heat_centers, self.p.heat_radii)
            t = t + gh @ self.p.heat_amp
        return t

    def edr(self, points: np.ndarray) -> np.ndarray:
        g = self._cell_gaussian(points, self.p.centers, self.p.radii)
        e = self.p.edr_bg * (1.0 + 0.15 * np.sin(3.1 * np.atleast_2d(points)[:, 0]))
        e = e + g @ self.p.edr_peak
        if len(self.p.heat_centers):
            gh = self._cell_gaussian(points, self.p.heat_centers, self.p.heat_radii)
            e = e + 0.18 * gh.sum(axis=1)
        return np.clip(e, 0.0, 0.9)

    def wind(self, points: np.ndarray, t: float | None = None) -> np.ndarray:
        """Return absolute wind vector (u, v, w) in m/s at N points."""
        pts = np.atleast_2d(points).astype(np.float64)
        tt = self.t if t is None else float(t)
        z = np.clip(pts[:, 2], 0.03, None)
        z_ref = 2.0
        speed = self.p.wind_ref * (z / z_ref) ** self.p.shear_exp
        direction = self.p.wind_dir + self.p.shear_dir_gain * (z - z_ref)
        u = speed * np.cos(direction)
        v = speed * np.sin(direction)

        # Shallow shear layer: a tanh profile produces a local vertical shear.
        jump = self.p.shear_amp * np.tanh((z - self.p.shear_z) / max(self.p.shear_width, 1e-3))
        u += jump * np.cos(self.p.shear_dir)
        v += jump * np.sin(self.p.shear_dir)

        # Cloud-cell circulation and downdraft.
        g = self._cell_gaussian(pts, self.p.centers, self.p.radii)
        dx = pts[:, None, 0] - self.p.centers[None, :, 0]
        dy = pts[:, None, 1] - self.p.centers[None, :, 1]
        rho = np.sqrt(dx * dx + dy * dy) + 1e-6
        tang_x = (-dy / rho) * self.p.circulation[None, :] * g
        tang_y = (dx / rho) * self.p.circulation[None, :] * g
        u = u + np.sum(tang_x, axis=1)
        v = v + np.sum(tang_y, axis=1)
        w = -np.sum(g * self.p.downdraft[None, :], axis=1)

        # Travelling gusts (two deterministic wave components).
        for j in range(len(self.p.gust_amp)):
            phase = (
                self.p.gust_k[j, 0] * pts[:, 0]
                + self.p.gust_k[j, 1] * pts[:, 1]
                - self.p.gust_omega[j] * tt
                + self.p.gust_phase[j]
            )
            s = np.sin(phase)
            u = u + self.p.gust_amp[j] * np.cos(self.p.gust_dir[j]) * s
            v = v + self.p.gust_amp[j] * np.sin(self.p.gust_dir[j]) * s
            w = w + 0.15 * self.p.gust_amp[j] * np.sin(0.7 * phase + 0.5)

        # Ornstein--Uhlenbeck turbulence, amplitude modulated by local EDR.
        if np.any(self.turb != 0.0):
            amp = 1.0 + 2.0 * self.edr(pts)
            u = u + self.turb[0] * amp
            v = v + self.turb[1] * amp
            w = w + self.turb[2] * amp

        return np.stack([u, v, w], axis=-1)

    def wind_gradient(self, points: np.ndarray, t: float | None = None, horizontal: bool = True) -> np.ndarray:
        """Return [du/dx, du/dy, du/dz, dv/dx, dv/dy, dv/dz] in s^-1."""
        pts = np.atleast_2d(points).astype(np.float64)
        eps_z = 0.05
        eps_h = 0.05
        pz1 = pts.copy(); pz1[:, 2] += eps_z
        pz0 = pts.copy(); pz0[:, 2] = np.maximum(pz0[:, 2] - eps_z, 0.01)
        w_z1 = self.wind(pz1, t); w_z0 = self.wind(pz0, t)
        dz = np.maximum(pz1[:, 2] - pz0[:, 2], 1e-6) * 1000.0
        dudz = (w_z1[:, 0] - w_z0[:, 0]) / dz
        dvdz = (w_z1[:, 1] - w_z0[:, 1]) / dz
        if not horizontal:
            zeros = np.zeros_like(dudz)
            return np.stack([zeros, zeros, dudz, zeros, zeros, dvdz], axis=-1)
        px1 = pts.copy(); px1[:, 0] += eps_h
        px0 = pts.copy(); px0[:, 0] -= eps_h
        py1 = pts.copy(); py1[:, 1] += eps_h
        py0 = pts.copy(); py0[:, 1] -= eps_h
        w_x1 = self.wind(px1, t); w_x0 = self.wind(px0, t)
        w_y1 = self.wind(py1, t); w_y0 = self.wind(py0, t)
        dx = 2 * eps_h * 1000.0
        dy = 2 * eps_h * 1000.0
        dudx = (w_x1[:, 0] - w_x0[:, 0]) / dx
        dudy = (w_y1[:, 0] - w_y0[:, 0]) / dy
        dvdx = (w_x1[:, 1] - w_x0[:, 1]) / dx
        dvdy = (w_y1[:, 1] - w_y0[:, 1]) / dy
        return np.stack([dudx, dudy, dudz, dvdx, dvdy, dvdz], axis=-1)

    # ------------------------------------------------------------------ #
    # Hazard fields
    # ------------------------------------------------------------------ #
    def hazard_components(self, points: np.ndarray, t: float | None = None) -> Dict[str, np.ndarray]:
        pts = np.atleast_2d(points)
        z = pts[:, 2]
        lwc = self.lwc(pts)
        temp = self.temperature(pts)
        edr = self.edr(pts)
        shear = self.wind_gradient(pts, t, horizontal=False)
        vert = np.sqrt(shear[:, 2] ** 2 + shear[:, 5] ** 2)
        horiz = np.sqrt(shear[:, 0] ** 2 + shear[:, 1] ** 2 + shear[:, 3] ** 2 + shear[:, 4] ** 2)
        shear_mag = np.maximum(vert, horiz)

        cloud_core = np.clip((lwc - 0.55) / 1.25, 0.0, 1.0) * 0.95
        ice_temp = np.exp(-0.5 * ((temp + 10.0) / 8.0) ** 2)
        icing = np.clip((lwc - 0.10) / 1.00, 0.0, 1.0) * ice_temp
        icing = icing * np.clip((z - 0.15) / 0.25, 0.0, 1.0)
        turb = np.clip((edr - 0.10) / 0.30, 0.0, 1.0)
        shear_h = np.clip((shear_mag - 0.010) / 0.040, 0.0, 1.0)
        heat = np.clip((temp - 30.0) / 8.0, 0.0, 1.0) * np.clip((1.2 - z) / 1.0, 0.0, 1.0)
        severity = np.maximum.reduce([cloud_core, icing, turb, shear_h, heat])
        return {
            "lwc": lwc,
            "temperature": temp,
            "edr": edr,
            "shear": shear_mag,
            "cloud_core": cloud_core,
            "icing": icing,
            "turbulence": turb,
            "shear_hazard": shear_h,
            "heat": heat,
            "severity": severity,
        }

    def hazard(self, points: np.ndarray, t: float | None = None) -> np.ndarray:
        return self.hazard_components(points, t)["severity"]

    def clearance(self, points: np.ndarray) -> np.ndarray:
        """Signed distance (km) to the nearest hazard-cell ellipsoid.

        Positive outside, negative inside.  This is a conservative proxy for
        the distance to the 0.5-severity boundary and is used only for
        evaluation, never by the policy.
        """
        pts = np.atleast_2d(points)
        best = np.full(pts.shape[0], 10.0, dtype=np.float64)
        active = self.p.lwc_peak > 0.45
        if np.any(active):
            c = self.p.centers[active]
            r = self.p.radii[active]
            d = (pts[:, None, :] - c[None, :, :]) / r[None, :, :]
            q = np.sqrt(np.sum(d * d, axis=-1))
            char_r = np.min(r, axis=1)[None, :]
            dist = (q - 1.0) * char_r
            best = np.minimum(best, np.min(dist, axis=1))
        return best

    def terrain_clearance(self, points: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(points)
        return pts[:, 2] - self.terrain_height(pts)

    # ------------------------------------------------------------------ #
    # Time integration for the turbulence state
    # ------------------------------------------------------------------ #
    def advance(self, dt: float) -> None:
        tau = 18.0
        rho = np.exp(-dt / tau)
        sigma = 1.0 + 2.5 * self.p.edr_bg
        self.turb = rho * self.turb + np.sqrt(max(1.0 - rho * rho, 1e-8)) * sigma * self.rng.standard_normal(3)
        self.t = self.t + dt

    def summary(self) -> Dict[str, float]:
        return {
            "wind_ref": float(self.p.wind_ref),
            "wind_dir_deg": float(np.degrees(self.p.wind_dir) % 360.0),
            "shear_exp": float(self.p.shear_exp),
            "shear_amp": float(self.p.shear_amp),
            "shear_z": float(self.p.shear_z),
            "gust_rms": float(np.sqrt(np.sum(self.p.gust_amp ** 2) / 2.0)),
            "lwc_peak_mean": float(np.mean(self.p.lwc_peak)),
            "lwc_peak_max": float(np.max(self.p.lwc_peak)) if len(self.p.lwc_peak) else 0.0,
            "edr_bg": float(self.p.edr_bg),
            "n_cells": int(len(self.p.lwc_peak)),
            "scenario_id": self.p.scenario_id,
        }
