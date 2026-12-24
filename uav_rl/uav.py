"""Reduced-order 3-DOF fixed/composite-wing UAV model with energy and icing."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Tuple

import numpy as np

G = 9.80665
RHO0 = 1.225


@dataclass
class UAVState:
    p: np.ndarray          # position [x, y, z] in km
    psi: float             # heading (rad)
    gamma: float           # flight-path angle (rad)
    V: float               # airspeed (m/s)
    energy_wh: float       # remaining battery energy (Wh)
    ice: float             # icing state [0, 1]
    omega: float = 0.0     # current turn rate (rad/s)
    gamma_dot: float = 0.0 # current flight-path-angle rate (rad/s)
    accel: float = 0.0     # current acceleration (m/s^2)
    power_w: float = 0.0
    energy_used_wh: float = 0.0
    heat_derate: float = 0.0


class UAVDynamics:
    def __init__(self, cfg: Dict):
        self.cfg = cfg

    def _derates(self, state: UAVState, temp_c: float) -> Dict[str, float]:
        c = self.cfg
        ice = float(np.clip(state.ice, 0.0, 1.0))
        heat = float(np.clip((temp_c - 30.0) / 10.0, 0.0, 1.0))
        cl_max = c["cl_max"] * (1.0 - c["ice_cl_max_loss"] * ice)
        cd0 = c["cd0"] * (1.0 + c["ice_cd0_gain"] * ice)
        gamma_max = np.radians(c["gamma_max_deg"]) * (
            1.0 - c["ice_climb_loss"] * ice - c["heat_climb_loss"] * heat
        )
        gamma_rate_max = np.radians(c["gamma_rate_max_deg"]) * (
            1.0 - 0.20 * ice - 0.08 * heat
        )
        bank_max = np.radians(c["bank_max_deg"]) * (1.0 - 0.12 * ice)
        rho = RHO0 * np.exp(-max(state.p[2], 0.0) / 8.5)
        v_stall = np.sqrt(2.0 * c["mass"] * G / max(rho * c["wing_area"] * cl_max, 1e-3))
        return {
            "ice": ice,
            "heat": heat,
            "cl_max": cl_max,
            "cd0": cd0,
            "gamma_max": gamma_max,
            "gamma_rate_max": gamma_rate_max,
            "bank_max": bank_max,
            "rho": rho,
            "v_stall": v_stall,
        }

    def step(
        self,
        state: UAVState,
        action: np.ndarray,
        wind_mps: np.ndarray,
        dt: float,
        temp_c: float,
        icing_severity: float,
    ) -> Tuple[UAVState, Dict[str, float]]:
        c = self.cfg
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(3), -1.0, 1.0)
        d = self._derates(state, temp_c)

        omega_max = G * np.tan(d["bank_max"]) / max(state.V, 8.0)
        desired_omega = a[0] * omega_max
        desired_gamma_dot = a[1] * d["gamma_rate_max"] * max(0.35, state.V / c["v_cruise"])
        desired_accel = a[2] * c["accel_max"]

        # First-order actuator/flight-control lag.
        alpha_t = min(dt / c["tau_turn"], 1.0)
        alpha_g = min(dt / c["tau_climb"], 1.0)
        alpha_v = min(dt / c["tau_speed"], 1.0)
        omega = state.omega + alpha_t * (desired_omega - state.omega)
        gamma_dot = state.gamma_dot + alpha_g * (desired_gamma_dot - state.gamma_dot)
        accel = state.accel + alpha_v * (desired_accel - state.accel)

        psi = state.psi + omega * dt
        gamma = float(np.clip(state.gamma + gamma_dot * dt, -d["gamma_max"], d["gamma_max"]))
        V = state.V + accel * dt
        v_min_eff = max(c["v_min"], 1.08 * d["v_stall"])
        V = float(np.clip(V, v_min_eff, c["v_max"]))

        air_vel = V * np.array(
            [np.cos(gamma) * np.cos(psi), np.cos(gamma) * np.sin(psi), np.sin(gamma)]
        )
        ground_vel = air_vel + np.asarray(wind_mps, dtype=np.float64).reshape(3)
        p = state.p + ground_vel * dt / 1000.0

        # Propulsion power: parasite + induced + climb, with icing/heat penalties.
        rho = d["rho"]
        cd0 = d["cd0"] * (1.0 + c["heat_power_gain"] * d["heat"])
        parasite = 0.5 * rho * V**3 * c["wing_area"] * cd0
        induced = 2.0 * (c["mass"] * G) ** 2 / max(
            rho * V * c["wing_area"] * np.pi * c["aspect_ratio"] * c["oswald"], 1e-6
        )
        climb = c["mass"] * G * max(V * np.sin(gamma), 0.0)
        power = (parasite + induced) / c["prop_eff"] + climb / max(c["prop_eff"], 0.5)
        used_wh = power * dt / 3600.0

        ice = state.ice
        if icing_severity > 0.20:
            ice = ice + c["ice_accum_rate"] * float(icing_severity) * dt
        else:
            ice = ice - c["ice_sublim_rate"] * dt
        ice = float(np.clip(ice, 0.0, 1.0))

        new_state = UAVState(
            p=p,
            psi=float(psi),
            gamma=gamma,
            V=V,
            energy_wh=max(state.energy_wh - used_wh, 0.0),
            ice=ice,
            omega=float(omega),
            gamma_dot=float(gamma_dot),
            accel=float(accel),
            power_w=float(power),
            energy_used_wh=state.energy_used_wh + used_wh,
            heat_derate=d["heat"],
        )
        info = {
            "power_w": float(power),
            "energy_used_wh": float(used_wh),
            "v_stall": float(d["v_stall"]),
            "v_min_eff": float(v_min_eff),
            "turn_radius_m": float(V / max(omega_max, 1e-4)),
            "icing_severity": float(icing_severity),
            "stall_margin": float(V / max(d["v_stall"], 1e-3) - 1.0),
            "ice": float(ice),
            "heat_derate": float(d["heat"]),
        }
        return new_state, info
