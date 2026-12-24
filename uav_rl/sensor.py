"""Forward-looking onboard radar/lidar model with noise, dropout and delay."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional

import numpy as np

from .atmosphere import Atmosphere
from .uav import UAVState


@dataclass
class Scan:
    points: np.ndarray          # (n_el, n_az, n_r, 3) world coordinates (km)
    hazard: np.ndarray          # (n_el, n_az, n_r) severity [0,1]
    wind: np.ndarray            # (n_el, n_az, n_r, 3) m/s
    temp: np.ndarray            # (n_el, n_az, n_r) degC
    valid: np.ndarray           # (n_el, n_az, n_r) bool
    t: float

    def hazard_at(self, points: np.ndarray, max_dist_km: float = 0.90) -> np.ndarray:
        """Nearest-neighbour query of the sensed hazard field."""
        pts = np.atleast_2d(points)
        flat_p = self.points.reshape(-1, 3)
        flat_h = self.hazard.reshape(-1)
        flat_v = self.valid.reshape(-1)
        d2 = np.sum((pts[:, None, :] - flat_p[None, :, :]) ** 2, axis=-1)
        d2 = np.where(flat_v[None, :], d2, 1e9)
        idx = np.argmin(d2, axis=1)
        d = np.sqrt(np.maximum(d2[np.arange(len(pts)), idx], 0.0))
        h = flat_h[idx]
        h = np.where(d <= max_dist_km, h, 0.0)
        return h

    def wind_at(self, points: np.ndarray, max_dist_km: float = 0.9) -> np.ndarray:
        pts = np.atleast_2d(points)
        flat_p = self.points.reshape(-1, 3)
        flat_w = self.wind.reshape(-1, 3)
        flat_v = self.valid.reshape(-1)
        d2 = np.sum((pts[:, None, :] - flat_p[None, :, :]) ** 2, axis=-1)
        d2 = np.where(flat_v[None, :], d2, 1e9)
        idx = np.argmin(d2, axis=1)
        d = np.sqrt(np.maximum(d2[np.arange(len(pts)), idx], 0.0))
        w = flat_w[idx]
        w = np.where((d <= max_dist_km)[:, None], w, 0.0)
        return w

    def temp_at(self, points: np.ndarray, max_dist_km: float = 0.9) -> np.ndarray:
        pts = np.atleast_2d(points)
        flat_p = self.points.reshape(-1, 3)
        flat_t = self.temp.reshape(-1)
        flat_v = self.valid.reshape(-1)
        d2 = np.sum((pts[:, None, :] - flat_p[None, :, :]) ** 2, axis=-1)
        d2 = np.where(flat_v[None, :], d2, 1e9)
        idx = np.argmin(d2, axis=1)
        d = np.sqrt(np.maximum(d2[np.arange(len(pts)), idx], 0.0))
        t = flat_t[idx]
        return np.where(d <= max_dist_km, t, 15.0)

    def weather_tensor(self) -> np.ndarray:
        """(8, n_el, n_az) tensor for the lightweight weather encoder."""
        haz = self.hazard.transpose(2, 0, 1)                  # (n_r, n_el, n_az)
        wind = self.wind.mean(axis=2).transpose(2, 0, 1)      # (3, n_el, n_az)
        temp = self.temp.mean(axis=2)[None, :, :]             # (1, n_el, n_az)
        return np.concatenate([haz, wind, temp], axis=0).astype(np.float32)


class ForwardSensor:
    def __init__(self, cfg: Dict):
        self.cfg = cfg
        self.n_az = int(cfg["n_az"])
        self.n_el = int(cfg["n_el"])
        self.n_r = int(cfg["n_r"])
        self.range_km = float(cfg["range_km"])
        self.az = np.radians(np.linspace(-cfg["fov_az_deg"] / 2, cfg["fov_az_deg"] / 2, self.n_az))
        self.el = np.radians(np.linspace(-cfg["fov_el_deg"] / 2, cfg["fov_el_deg"] / 2, self.n_el))
        self.ranges = np.linspace(self.range_km / self.n_r, self.range_km, self.n_r)
        self.history_len = max(int(cfg.get("predictor_history", 5)), int(cfg.get("delay_steps", 1)) + 1)
        self.history: Deque[Scan] = deque(maxlen=self.history_len)

    def reset(self) -> None:
        self.history.clear()

    def weather_stack(self, n: int = 5) -> np.ndarray:
        """(n, 8, n_el, n_az) causal history, left-padded with the oldest frame."""
        frames = [s.weather_tensor() for s in list(self.history)[-int(n):]]
        if not frames:
            shape = (8, self.n_el, self.n_az)
            return np.zeros((int(n), *shape), dtype=np.float32)
        while len(frames) < int(n):
            frames.insert(0, frames[0])
        return np.stack(frames[: int(n)], axis=0).astype(np.float32)

    def _ray_points(self, state: UAVState) -> np.ndarray:
        f = np.array(
            [
                np.cos(state.gamma) * np.cos(state.psi),
                np.cos(state.gamma) * np.sin(state.psi),
                np.sin(state.gamma),
            ]
        )
        right = np.array([-np.sin(state.psi), np.cos(state.psi), 0.0])
        up = np.cross(right, f)
        up = up / max(np.linalg.norm(up), 1e-9)
        rr, ee, aa = np.meshgrid(self.ranges, self.el, self.az, indexing="ij")
        rr = rr.transpose(1, 2, 0)  # (n_el, n_az, n_r)
        ee = ee.transpose(1, 2, 0)
        aa = aa.transpose(1, 2, 0)
        dirs = (
            f[None, None, None, :] * (rr * np.cos(ee) * np.cos(aa))[..., None]
            + right[None, None, None, :] * (rr * np.cos(ee) * np.sin(aa))[..., None]
            + up[None, None, None, :] * (rr * np.sin(ee))[..., None]
        )
        return state.p[None, None, None, :] + dirs

    def scan(
        self,
        state: UAVState,
        atmosphere: Atmosphere,
        rng: np.random.Generator,
        t: float,
        noise_scale: float = 1.0,
        delay_steps: Optional[int] = None,
        enable_noise: bool = True,
    ) -> Scan:
        pts = self._ray_points(state)
        flat = pts.reshape(-1, 3)
        comp = atmosphere.hazard_components(flat, t)
        wind = atmosphere.wind(flat, t)
        temp = comp["temperature"]
        haz = comp["severity"]

        shape = (self.n_el, self.n_az, self.n_r)
        haz = haz.reshape(shape)
        wind = wind.reshape(*shape, 3)
        temp = temp.reshape(shape)

        valid = np.ones(shape, dtype=bool)
        if enable_noise and noise_scale > 0:
            r_norm = (pts[..., 2] * 0 + np.linspace(0, 1, self.n_r)[None, None, :])
            sigma = (self.cfg["hazard_noise"] + self.cfg["range_noise_gain"] * r_norm) * noise_scale
            haz = np.clip(haz + rng.normal(0.0, sigma, size=shape), 0.0, 1.0)
            wsigma = self.cfg["wind_noise"] * noise_scale * (1.0 + 0.3 * r_norm)
            wind = wind + rng.normal(0.0, 1.0, size=wind.shape) * wsigma[..., None]
            tsigma = self.cfg["temp_noise"] * noise_scale
            temp = temp + rng.normal(0.0, tsigma, size=shape)
            drop = rng.random(shape) < (self.cfg.get("dropout_prob", 0.0) * min(noise_scale, 2.0))
            valid = ~drop
            haz = np.where(valid, haz, 0.0)

        scan = Scan(points=pts, hazard=haz, wind=wind, temp=temp, valid=valid, t=t)
        self.history.append(scan)
        d = int(self.cfg.get("delay_steps", 1) if delay_steps is None else delay_steps)
        d = max(0, d)
        if len(self.history) <= d:
            return self.history[0]
        return self.history[-(d + 1)]
