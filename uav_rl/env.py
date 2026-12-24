"""Partially observable UAV local-correction environment.

The environment exposes a dict observation:
    weather : (8, n_el, n_az) onboard sensor tensor
    state   : (24,) proprioceptive / mission features

The true atmospheric fields are used only for dynamics, reward/cost and
evaluation.  The policy sees the delayed, noisy forward sensor scan.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .atmosphere import Atmosphere
from .scenarios import sample_atmosphere
from .sensor import ForwardSensor, Scan
from .uav import UAVDynamics, UAVState


class UAVLocalCorrectionEnv:
    metadata = {"render_modes": []}

    def __init__(
        self,
        cfg: Dict[str, Any],
        split: str = "train",
        seed: int = 0,
        scenario: Optional[Atmosphere] = None,
        control_dt: Optional[float] = None,
        action_delay_steps: Optional[int] = None,
        sensor_delay_steps: Optional[int] = None,
        sensor_noise_scale: float = 1.0,
        injected_latency_ms: float = 0.0,
        use_shield: Optional[bool] = None,
        wind_scale: float = 1.0,
        gust_scale: float = 1.0,
        residual_mode: Optional[bool] = None,
        rate_limit: Optional[bool] = None,
        difficulty: float = 1.0,
        domain_randomization: Optional[bool] = None,
    ):
        self.cfg = cfg
        self.split = split
        self.base_seed = int(seed)
        self.scenario = scenario
        self.control_dt = float(control_dt if control_dt is not None else cfg["domain"]["control_dt"])
        self.integration_dt = float(cfg["domain"]["integration_dt"])
        self.n_sub = max(1, int(round(self.control_dt / self.integration_dt)))
        self.dt_sub = self.control_dt / self.n_sub
        self.max_duration = float(cfg["domain"].get("max_duration", 800.0))
        self.max_steps = max(1, int(round(self.max_duration / self.control_dt)))
        self.sensor_noise_scale = float(sensor_noise_scale)
        self.injected_latency_ms = float(injected_latency_ms)
        self.wind_scale = float(wind_scale)
        self.gust_scale = float(gust_scale)
        self.difficulty = float(np.clip(difficulty, 0.0, 1.0))
        self.domain_randomization = bool(
            cfg["rl"].get("domain_randomization", False) if domain_randomization is None else domain_randomization
        )
        self.dr_noise_range = cfg["rl"].get("dr_noise_scale", [0.5, 2.0])
        self.episode_noise_scale = self.sensor_noise_scale
        self.cvar_alpha = float(cfg["rl"].get("cvar_alpha", 0.9))
        self.cvar_coef = float(cfg["rl"].get("cvar_coef", 0.0))
        self.cvar_budget = float(cfg["rl"].get("cvar_budget", 0.5))
        self.cost_intrusion_threshold = float(cfg["rl"].get("cost_intrusion_threshold", 0.5))
        self.cost_history: list = []

        edge = cfg.get("edge", {})
        base_ad = int(edge.get("action_delay_steps", 1) if action_delay_steps is None else action_delay_steps)
        base_sd = int(edge.get("sensor_delay_steps", 1) if sensor_delay_steps is None else sensor_delay_steps)
        extra = int(math.ceil((self.injected_latency_ms / 1000.0) / self.control_dt)) if self.injected_latency_ms > 0 else 0
        self.action_delay_steps = max(0, base_ad + extra)
        self.sensor_delay_steps = max(0, base_sd + extra)
        self.use_shield = bool(cfg["rl"].get("use_shield", True) if use_shield is None else use_shield)
        self.residual_mode = bool(cfg["rl"].get("residual", True) if residual_mode is None else residual_mode)
        self.rate_limit = bool(cfg["rl"].get("rate_limit", True) if rate_limit is None else rate_limit)
        self.max_command_rate = float(cfg["rl"].get("max_command_rate", 0.35))
        self.envelope = bool(cfg["rl"].get("envelope", False))
        self.envelope_terrain_km = float(cfg["rl"].get("envelope_terrain_km", 0.45))
        self.speed_floor = float(cfg["rl"].get("speed_floor", -1.0))
        self.recovery = bool(cfg["rl"].get("recovery", False))
        self.recovery_radius_km = float(cfg["rl"].get("recovery_radius_km", 3.0))
        self.recovery_margin_s = float(cfg["rl"].get("recovery_margin_s", 60.0))
        self.recovery_residual_scale = float(cfg["rl"].get("recovery_residual_scale", 0.15))
        self.last_policy_action = np.zeros(3)
        self.prev_command = np.zeros(3)

        self.domain = cfg["domain"]
        self.start = np.asarray(self.domain["start"], dtype=np.float64)
        self.goal = np.asarray(self.domain["goal"], dtype=np.float64)
        self.uav_cfg = cfg["uav"]
        self.reward_cfg = cfg["reward"]
        self.dynamics = UAVDynamics(cfg["uav"])
        sensor_cfg = dict(cfg["sensor"])
        sensor_cfg["predictor_history"] = int(cfg["rl"].get("predictor_history", 5))
        self.sensor = ForwardSensor(sensor_cfg)
        self.shield = None
        if self.use_shield:
            from .algorithms.shield import SafetyShield

            self.shield = SafetyShield(cfg["rl"])

        self.rng = np.random.default_rng(self.base_seed + 12345)
        self.atm: Optional[Atmosphere] = None
        self.state: Optional[UAVState] = None
        self.scan: Optional[Scan] = None
        self.action_queue: deque = deque()
        self.t = 0.0
        self.step_idx = 0
        self.prev_action = np.zeros(3)
        self.traj: list = []
        self.actions: list = []
        self.hazards: list = []
        self.clearances: list = []
        self.terrain_clearances: list = []
        self.shield_flags: list = []
        self.path_length_km = 0.0
        self.energy_used_wh = 0.0
        self.min_clearance = 10.0
        self.min_terrain_clearance = 10.0
        self.intrusions = 0
        self.severe = 0
        self.steps = 0
        self.crash = False
        self.reached = False
        self.success = False
        self.done = False
        self.last_info: Dict[str, Any] = {}
        self._route_setup()

    # ------------------------------------------------------------------ #
    # Geometry helpers
    # ------------------------------------------------------------------ #
    def _route_setup(self) -> None:
        d = self.goal - self.start
        self.route_len = float(np.linalg.norm(d))
        self.route_unit = d / max(self.route_len, 1e-9)
        self.route_unit_h = np.array([d[0], d[1], 0.0])
        self.route_len_h = float(np.linalg.norm(self.route_unit_h))
        self.route_unit_h = self.route_unit_h / max(self.route_len_h, 1e-9)
        self.route_right = np.array([-self.route_unit_h[1], self.route_unit_h[0], 0.0])
        self.goal_heading = math.atan2(d[1], d[0])

    def _route_coords(self, p: np.ndarray) -> Tuple[float, float, float]:
        s = float(np.dot(p - self.start, self.route_unit_h))
        lateral = float(np.dot(p - self.start, self.route_right))
        z_nom = self.start[2] + (self.goal[2] - self.start[2]) * np.clip(s / max(self.route_len_h, 1e-9), 0.0, 1.5)
        vertical = float(p[2] - z_nom)
        return s, lateral, vertical

    def _wrap(self, angle: float) -> float:
        return float((angle + np.pi) % (2 * np.pi) - np.pi)

    def _nominal_action(self) -> np.ndarray:
        """Hazard-agnostic path-following prior (used for residual learning)."""
        st = self.state
        d = self.goal - st.p
        herr = self._wrap(math.atan2(d[1], d[0]) - st.psi)
        hdist = max(math.hypot(d[0], d[1]), 1e-6)
        gamma_des = math.atan2(d[2], hdist)
        return np.array(
            [
                np.clip(herr / 0.50, -1.0, 1.0),
                np.clip((gamma_des - st.gamma) / 0.18, -1.0, 1.0),
                np.clip((25.0 - st.V) / 5.0, -1.0, 1.0),
            ],
            dtype=np.float64,
        )

    # ------------------------------------------------------------------ #
    # Reset
    # ------------------------------------------------------------------ #
    def reset(
        self,
        seed: Optional[int] = None,
        scenario_seed: Optional[int] = None,
        split: Optional[str] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        if seed is not None:
            self.base_seed = int(seed)
            self.rng = np.random.default_rng(self.base_seed + 12345)
        if split is not None:
            self.split = split
        sseed = int(self.base_seed if scenario_seed is None else scenario_seed)
        if self.domain_randomization and self.split == "train":
            self.episode_noise_scale = float(
                self.rng.uniform(float(self.dr_noise_range[0]), float(self.dr_noise_range[1]))
            )
        else:
            self.episode_noise_scale = self.sensor_noise_scale
        if self.scenario is None:
            self.atm = sample_atmosphere(
                self.cfg,
                self.split,
                sseed,
                difficulty=self.difficulty,
                domain_randomization=self.domain_randomization,
            )
        else:
            self.atm = self.scenario
        self.atm.t = 0.0
        self.atm.turb = np.zeros(3)

        psi0 = self.goal_heading
        gamma0 = math.atan2(self.goal[2] - self.start[2], self.route_len_h)
        self.state = UAVState(
            p=self.start.copy(),
            psi=psi0,
            gamma=gamma0,
            V=float(self.uav_cfg["v_cruise"]),
            energy_wh=float(self.uav_cfg["battery_kwh"]) * 1000.0,
            ice=0.0,
        )
        self.t = 0.0
        self.step_idx = 0
        self.prev_action = np.zeros(3)
        self.last_policy_action = np.zeros(3)
        self.prev_command = np.zeros(3)
        self.prev_goal_dist = float(np.linalg.norm(self.goal - self.start))
        self.traj = []
        self.actions = []
        self.hazards = []
        self.clearances = []
        self.terrain_clearances = []
        self.shield_flags = []
        self.path_length_km = 0.0
        self.energy_used_wh = 0.0
        self.min_clearance = 10.0
        self.min_terrain_clearance = 10.0
        self.intrusions = 0
        self.severe = 0
        self.steps = 0
        self.cost_history = []
        self.crash = False
        self.reached = False
        self.success = False
        self.done = False
        self.action_queue = deque([np.zeros(3) for _ in range(self.action_delay_steps)])
        self.sensor.reset()
        self.scan = self.sensor.scan(
            self.state,
            self.atm,
            self.rng,
            self.t,
            noise_scale=self.episode_noise_scale,
            delay_steps=0,
            enable_noise=True,
        )
        obs = self._observation(self.scan, self.state)
        self.last_info = {"scenario": self.atm.summary(), "time": self.t}
        self._append_traj()
        return obs, dict(self.last_info)

    # ------------------------------------------------------------------ #
    # Step
    # ------------------------------------------------------------------ #
    def step(self, action: np.ndarray) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        assert self.state is not None and self.atm is not None and self.scan is not None
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(3), -1.0, 1.0)
        # Platform-level envelope, terminal recovery and rate limiting apply to
        # every method, including the model-free/sampling planners, so that the
        # comparison isolates the hazard-aware policy from low-level flyability.
        d_goal = float(np.linalg.norm(self.goal - self.state.p))
        if self.recovery and d_goal < self.recovery_radius_km and self.t > self.domain["time_window"][0] - self.recovery_margin_s:
            if self.residual_mode:
                action = action * self.recovery_residual_scale
            else:
                nom = self._nominal_action()
                action = nom + self.recovery_residual_scale * (action - nom)
        if self.envelope:
            tc_now = float(self.atm.terrain_clearance(self.state.p[None, :])[0]) if self.atm is not None else 10.0
            if tc_now < self.envelope_terrain_km:
                action[0] *= 0.3
                action[1] = max(action[1], 0.8)
            if self.state.V < 18.5:
                action[2] = max(action[2], 0.4)
            if self.speed_floor > -1.0:
                action[2] = max(action[2], self.speed_floor)
            if self.t > 550.0 and d_goal > 4.0:
                action[2] = max(action[2], 0.35)  # deadline-aware speed floor
        action = np.clip(action, -1.0, 1.0)
        self.last_policy_action = action.copy()
        if self.residual_mode:
            command = np.clip(self._nominal_action() + action, -1.0, 1.0)
        else:
            command = action.copy()
        if self.rate_limit:
            delta = np.clip(command - self.prev_command, -self.max_command_rate, self.max_command_rate)
            command = np.clip(self.prev_command + delta, -1.0, 1.0)
        self.prev_command = command.copy()
        if self.action_delay_steps > 0:
            applied = self.action_queue.popleft()
            self.action_queue.append(command.copy())
        else:
            applied = command.copy()

        shield_info = {"shield_intervened": 0.0, "shield_risk": 0.0, "shield_action_delta": 0.0}
        if self.shield is not None:
            applied, shield_info = self.shield.project(
                self.state,
                applied,
                self.scan,
                self.atm,
                self.control_dt,
                self.goal,
            )

        old_p = self.state.p.copy()
        old_s, _, _ = self._route_coords(old_p)
        old_goal_dist = float(np.linalg.norm(self.goal - old_p))
        reward = 0.0
        info_step: Dict[str, Any] = {}
        icing_sev = 0.0
        comp0 = self.atm.hazard_components(old_p[None, :], self.t)
        icing_sev = float(comp0["icing"][0])

        for _ in range(self.n_sub):
            wind = self.atm.wind(self.state.p[None, :], self.t)[0]
            if self.wind_scale != 1.0:
                wind = wind * self.wind_scale
            temp = float(self.atm.temperature(self.state.p[None, :])[0])
            self.state, uav_info = self.dynamics.step(
                self.state,
                applied,
                wind,
                self.dt_sub,
                temp,
                icing_sev,
            )
            self.t += self.dt_sub
            self.atm.advance(self.dt_sub)
            if self._out_of_bounds(self.state.p) or self.state.energy_wh <= 0.0:
                self.crash = True
                break

        p = self.state.p
        displacement = float(np.linalg.norm(p - old_p))
        self.path_length_km += displacement
        new_s, lateral, vertical = self._route_coords(p)
        comp = self.atm.hazard_components(p[None, :], self.t)
        severity = float(comp["severity"][0])
        clearance = float(self.atm.clearance(p[None, :])[0])
        terrain_clearance = float(self.atm.terrain_clearance(p[None, :])[0])
        self.min_clearance = min(self.min_clearance, clearance)
        self.min_terrain_clearance = min(self.min_terrain_clearance, terrain_clearance)
        self.intrusions += int(severity > 0.5)
        self.severe += int(severity > 0.8)
        self.steps += 1
        self.energy_used_wh += float(uav_info["energy_used_wh"])
        # CMDP cost: binary hazard-intrusion event.  With the per-step average
        # constraint d=0.015 this directly bounds the intrusion rate at 1.5%,
        # so the constraint is on the same quantity that is reported.
        step_cost = 1.0 if severity > self.cost_intrusion_threshold else 0.0
        # Causal tail-risk (CVaR) shaping on severity.  It is a reward-side
        # distributional regulariser, not a second constraint, so the binary
        # intrusion cost is not double-counted.
        self.cost_history.append(float(severity))
        cvar_penalty = 0.0
        if self.cvar_coef > 0.0:
            arr = np.asarray(self.cost_history, dtype=np.float64)
            k = max(1, int(math.ceil((1.0 - self.cvar_alpha) * len(arr))))
            tail_mean = float(np.mean(np.sort(arr)[-k:]))
            cvar_penalty = self.cvar_coef * max(0.0, tail_mean - self.cvar_budget)
            reward -= cvar_penalty

        # Advance the onboard sensor: the returned scan is delayed by
        # self.sensor_delay_steps control ticks.
        self.scan = self.sensor.scan(
            self.state,
            self.atm,
            self.rng,
            self.t,
            noise_scale=self.episode_noise_scale,
            delay_steps=self.sensor_delay_steps,
            enable_noise=True,
        )

        # Reward: progress along the nominal route, safety, energy, smoothness.
        progress = (new_s - old_s) / max(self.state.V * self.control_dt / 1000.0, 1e-6)
        goal_progress = (old_goal_dist - float(np.linalg.norm(self.goal - p))) / max(self.state.V * self.control_dt / 1000.0, 1e-6)
        rcfg = self.reward_cfg
        reward += rcfg["progress"] * progress
        reward += float(rcfg.get("goal_progress", 0.0)) * goal_progress
        reward -= rcfg["hazard_penalty"] * severity
        near_h = float(np.max(self.scan.hazard[:, :, :2])) if self.scan is not None else 0.0
        reward -= float(rcfg.get("lookahead_penalty", 0.0)) * near_h ** 2
        reward -= float(rcfg.get("clearance_penalty", 0.0)) * max(0.0, 0.8 - clearance) / 0.8
        reward -= rcfg["energy_penalty"] * float(uav_info["energy_used_wh"])
        reward -= rcfg["smooth_penalty"] * float(np.sum((applied - self.prev_action) ** 2))
        reward -= rcfg["effort_penalty"] * float(np.sum(applied ** 2))
        reward -= rcfg["lateral_tube_penalty"] * max(0.0, abs(lateral) - self.domain["corridor_lateral"]) ** 2
        reward -= rcfg["vertical_tube_penalty"] * max(0.0, abs(vertical) - self.domain["corridor_vertical"]) ** 2
        reward -= rcfg["time_penalty"]

        # Terminal conditions.
        dh = math.hypot(p[0] - self.goal[0], p[1] - self.goal[1])
        dv = abs(p[2] - self.goal[2])
        self.reached = (dh <= self.domain["arrival_radius_h"]) and (dv <= self.domain["arrival_radius_v"])
        window_ok = self.domain["time_window"][0] <= self.t <= self.domain["time_window"][1]
        if self.reached and window_ok:
            reward += rcfg["success_bonus"] + rcfg["window_bonus"]
            self.success = True
            self.done = True
        elif self.reached and self.t > self.domain["time_window"][1]:
            reward -= 10.0
            self.done = True
        elif self.reached and self.t < self.domain["time_window"][0]:
            reward += 5.0
        if terrain_clearance < self.uav_cfg["terrain_margin"]:
            self.crash = True
            reward -= rcfg["crash_penalty"]
            self.done = True
        if self._out_of_bounds(p) or self.state.energy_wh <= 0:
            self.crash = True
            reward -= rcfg["crash_penalty"]
            self.done = True

        truncated = False
        if not self.done and (self.step_idx + 1 >= self.max_steps or self.t >= self.max_duration - 1e-9):
            truncated = True

        self.prev_action = applied.copy()
        self.step_idx += 1
        self._append_traj(severity)
        obs = self._observation(self.scan, self.state)
        info_step = {
            "cost": float(step_cost),
            "cost_cvar": float(cvar_penalty),
            "cost_severity": float(severity),
            "severity": severity,
            "clearance": clearance,
            "terrain_clearance": terrain_clearance,
            "lateral": lateral,
            "vertical": vertical,
            "progress": float(new_s / max(self.route_len_h, 1e-9)),
            "applied_action": applied.copy(),
            "policy_action": action.copy(),
            "shield_intervened": float(shield_info.get("shield_intervened", 0.0)),
            "shield_risk": float(shield_info.get("shield_risk", 0.0)),
            "shield_action_delta": float(shield_info.get("shield_action_delta", 0.0)),
            "energy_used_wh": float(uav_info["energy_used_wh"]),
            "power_w": float(uav_info["power_w"]),
            "ice": float(self.state.ice),
            "heat_derate": float(self.state.heat_derate),
            "stall_margin": float(uav_info["stall_margin"]),
            "reached": bool(self.reached),
            "window_ok": bool(window_ok),
            "success": bool(self.success),
            "crash": bool(self.crash),
            "time": float(self.t),
        }
        self.shield_flags.append(float(shield_info.get("shield_intervened", 0.0)))
        self.last_info = info_step
        if self.done or truncated:
            info_step["episode"] = self._episode_metrics()
        return obs, float(reward), bool(self.done), bool(truncated), info_step

    def _append_traj(self, severity: float = 0.0) -> None:
        self.traj.append(self.state.p.copy())
        self.actions.append(self.prev_action.copy())
        self.hazards.append(float(severity))
        self.clearances.append(float(self.atm.clearance(self.state.p[None, :])[0]) if self.atm is not None else 10.0)
        self.terrain_clearances.append(
            float(self.atm.terrain_clearance(self.state.p[None, :])[0]) if self.atm is not None else 10.0
        )

    def _out_of_bounds(self, p: np.ndarray) -> bool:
        x, y, z = p
        return (
            x < self.domain["x"][0] - 0.5
            or x > self.domain["x"][1] + 0.5
            or y < self.domain["y"][0] - 0.5
            or y > self.domain["y"][1] + 0.5
            or z < 0.02
            or z > self.domain["z"][1] + 0.5
        )

    # ------------------------------------------------------------------ #
    # Observation
    # ------------------------------------------------------------------ #
    def _observation(self, scan: Scan, state: UAVState) -> Dict[str, np.ndarray]:
        p = state.p
        s, lateral, vertical = self._route_coords(p)
        dh = math.hypot(self.goal[0] - p[0], self.goal[1] - p[1])
        heading_error = self._wrap(math.atan2(self.goal[1] - p[1], self.goal[0] - p[0]) - state.psi)
        terrain_clearance = float(self.atm.terrain_clearance(p[None, :])[0])
        wind_local = scan.wind_at(p[None, :], max_dist_km=10.0)[0] / 10.0
        hmax = float(np.max(scan.hazard))
        queued = np.zeros(3) if len(self.action_queue) == 0 else np.concatenate(list(self.action_queue))
        if len(queued) < 3:
            queued = np.zeros(3)
        nominal = self._nominal_action()
        state_feat = np.array(
            [
                np.clip(s / max(self.route_len_h, 1e-9), 0.0, 1.5),
                np.clip(lateral / self.domain["corridor_lateral"], -3.0, 3.0),
                np.clip(vertical / self.domain["corridor_vertical"], -3.0, 3.0),
                p[2] / self.domain["z"][1],
                state.V / self.uav_cfg["v_max"],
                state.gamma / np.radians(self.uav_cfg["gamma_max_deg"]),
                math.sin(heading_error),
                math.cos(heading_error),
                dh / 20.0,
                terrain_clearance / 2.0,
                state.ice,
                state.heat_derate,
                state.energy_wh / max(self.uav_cfg["battery_kwh"] * 1000.0, 1e-6),
                self.t / max(self.max_duration, 1e-6),
                self.prev_action[0],
                self.prev_action[1],
                self.prev_action[2],
                queued[0],
                queued[1],
                queued[2],
                hmax,
                wind_local[0],
                wind_local[1],
                wind_local[2],
                nominal[0],
                nominal[1],
                nominal[2],
            ],
            dtype=np.float32,
        )
        hist_len = int(self.cfg["rl"].get("predictor_history", 5))
        return {
            "weather": scan.weather_tensor(),
            "weather_hist": self.sensor.weather_stack(hist_len),
            "state": state_feat,
        }

    # ------------------------------------------------------------------ #
    # Episode metrics
    # ------------------------------------------------------------------ #
    def _episode_metrics(self) -> Dict[str, Any]:
        traj = np.asarray(self.traj, dtype=np.float64)
        acts = np.asarray(self.actions, dtype=np.float64)
        n = max(len(traj), 1)
        dt = self.control_dt
        T = len(traj)
        if T >= 3:
            vel = np.diff(traj, axis=0) * 1000.0 / dt
            acc = np.diff(vel, axis=0) / dt
            jerk = np.diff(acc, axis=0) / dt
            jerk_rms = float(np.sqrt(np.mean(np.sum(jerk ** 2, axis=1)))) if len(jerk) else 0.0
            speed = np.linalg.norm(vel, axis=1) + 1e-6
            cross = np.linalg.norm(np.cross(vel[:-1], acc), axis=1)
            curvature = float(np.mean(cross / (speed[: len(acc)] ** 3))) if len(acc) else 0.0
        else:
            jerk_rms = 0.0
            curvature = 0.0
        # Correction events: sustained lateral/climb manoeuvres, with a
        # minimum duration and a refractory gap to avoid counting sensor noise.
        corr = 0
        if len(acts) >= 3:
            for arr in (acts[:, 0], acts[:, 1]):
                active = np.abs(arr) > 0.25
                i = 0
                last_end = -10**9
                while i < len(active):
                    if not active[i]:
                        i += 1
                        continue
                    j = i
                    while j + 1 < len(active) and active[j + 1]:
                        j += 1
                    if (j - i + 1) >= 2 and (i - last_end) >= 5:
                        corr += 1
                        last_end = j
                    i = j + 1
        dh = math.hypot(self.goal[0] - self.state.p[0], self.goal[1] - self.state.p[1])
        dv = abs(self.goal[2] - self.state.p[2])
        arrival_time = self.t if self.success else float("nan")

        def _tail_mean(values: list, alpha: float, upper: bool) -> float:
            arr = np.asarray(values, dtype=np.float64) if values else np.zeros(1)
            k = max(1, int(math.ceil((1.0 - alpha) * len(arr))))
            ordered = np.sort(arr)
            return float(np.mean(ordered[-k:] if upper else ordered[:k]))

        return {
            "success": float(self.success),
            "safe_success": float(self.success and self.severe == 0),
            "collision": float(self.crash),
            "arrival_time": arrival_time,
            "time": float(self.t),
            "window_ok": float(bool(self.success)),
            "final_error_km": float(math.hypot(dh, dv)),
            "final_error_h_km": float(dh),
            "final_error_v_km": float(dv),
            "path_length_km": float(self.path_length_km),
            "energy_wh": float(self.energy_used_wh),
            "mean_power_w": float(self.energy_used_wh * 3600.0 / max(self.t, 1e-6)),
            "hazard_mean": float(np.mean(self.hazards)) if self.hazards else 0.0,
            "intrusion_rate": float(self.intrusions / n),
            "severe_rate": float(self.severe / n),
            "min_clearance_km": float(self.min_clearance),
            "min_terrain_clearance_km": float(self.min_terrain_clearance),
            "cvar_hazard": _tail_mean(self.hazards, self.cvar_alpha, upper=True),
            "cvar_clearance_km": _tail_mean(self.clearances, self.cvar_alpha, upper=False),
            "worst5_clearance_km": _tail_mean(self.clearances, 0.95, upper=False),
            "dr_noise_scale": float(self.episode_noise_scale) if self.domain_randomization else 1.0,
            "jerk_rms": float(jerk_rms),
            "curvature_mean": float(curvature),
            "corrections": int(corr),
            "shield_interventions": int(np.sum(np.asarray(self.shield_flags) > 0.5)) if self.shield_flags else 0,
            "shield_rate": float(np.mean(np.asarray(self.shield_flags) > 0.5)) if self.shield_flags else 0.0,
            "steps": int(self.steps),
            "duration": float(self.t),
            "control_hz": float(1.0 / self.control_dt),
            "action_delay_steps": int(self.action_delay_steps),
            "sensor_delay_steps": int(self.sensor_delay_steps),
            "injected_latency_ms": float(self.injected_latency_ms),
            "scenario_id": self.atm.summary().get("scenario_id", "") if self.atm is not None else "",
            "trajectory": traj.tolist(),
        }
