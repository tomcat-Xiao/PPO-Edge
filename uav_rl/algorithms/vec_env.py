"""Minimal sequential vectorised environment wrapper."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..env import UAVLocalCorrectionEnv


class VecEnv:
    def __init__(
        self,
        cfg: Dict[str, Any],
        n_envs: int,
        seed: int,
        split: str = "train",
        use_shield: Optional[bool] = None,
        sensor_noise_scale: float = 1.0,
        wind_scale: float = 1.0,
        control_dt: Optional[float] = None,
        injected_latency_ms: float = 0.0,
        difficulty: float = 1.0,
    ):
        self.cfg = cfg
        self.n_envs = int(n_envs)
        self.seed = int(seed)
        self.split = split
        self.envs: List[UAVLocalCorrectionEnv] = []
        self.episode_counters = [0 for _ in range(self.n_envs)]
        self.ep_returns = np.zeros(self.n_envs)
        self.ep_costs = np.zeros(self.n_envs)
        self.ep_steps = np.zeros(self.n_envs, dtype=int)
        self.ep_shield = np.zeros(self.n_envs)
        self.episode_logs: List[Dict[str, Any]] = []
        for i in range(self.n_envs):
            env = UAVLocalCorrectionEnv(
                cfg,
                split=split,
                seed=seed + i * 1000,
                use_shield=use_shield,
                sensor_noise_scale=sensor_noise_scale,
                wind_scale=wind_scale,
                control_dt=control_dt,
                injected_latency_ms=injected_latency_ms,
                difficulty=difficulty,
            )
            self.envs.append(env)

    def set_difficulty(self, difficulty: float) -> None:
        for env in self.envs:
            env.difficulty = float(min(max(difficulty, 0.0), 1.0))

    def _next_seed(self, i: int) -> int:
        ep = self.episode_counters[i]
        self.episode_counters[i] += 1
        return int(self.seed * 1_000_000 + i * 100_000 + ep * 7919 + 17)

    def _reset_one(self, i: int):
        obs, info = self.envs[i].reset(
            seed=self.seed + i * 1000 + self.episode_counters[i],
            scenario_seed=self._next_seed(i),
            split=self.split,
        )
        return obs

    def reset(self) -> Dict[str, np.ndarray]:
        obs_list = [self._reset_one(i) for i in range(self.n_envs)]
        return self._stack(obs_list)

    def _stack(self, obs_list: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
        return {k: np.stack([o[k] for o in obs_list]).astype(np.float32) for k in obs_list[0]}

    def step(self, actions: np.ndarray):
        obs_list = []
        rewards = np.zeros(self.n_envs, dtype=np.float32)
        dones = np.zeros(self.n_envs, dtype=bool)
        timeouts = np.zeros(self.n_envs, dtype=bool)
        infos: List[Dict[str, Any]] = [{} for _ in range(self.n_envs)]
        for i, env in enumerate(self.envs):
            obs, r, terminated, truncated, info = env.step(actions[i])
            self.ep_returns[i] += float(r)
            self.ep_costs[i] += float(info.get("cost", 0.0))
            self.ep_steps[i] += 1
            self.ep_shield[i] += float(info.get("shield_intervened", 0.0))
            done = bool(terminated or truncated)
            if done:
                ep = dict(info.get("episode", {}))
                ep.pop("trajectory", None)
                ep.update(
                    {
                        "train_return": float(self.ep_returns[i]),
                        "train_cost_mean": float(self.ep_costs[i] / max(self.ep_steps[i], 1)),
                        "train_steps": int(self.ep_steps[i]),
                        "train_shield_rate": float(self.ep_shield[i] / max(self.ep_steps[i], 1)),
                        "terminated": bool(terminated),
                        "truncated": bool(truncated),
                    }
                )
                self.episode_logs.append(ep)
                obs = self._reset_one(i)
                self.ep_returns[i] = 0.0
                self.ep_costs[i] = 0.0
                self.ep_steps[i] = 0
                self.ep_shield[i] = 0.0
            obs_list.append(obs)
            rewards[i] = float(r)
            dones[i] = done
            timeouts[i] = bool(truncated)
            infos[i] = info
        return self._stack(obs_list), rewards, dones, timeouts, infos

    def dump_logs(self) -> List[Dict[str, Any]]:
        logs = self.episode_logs
        self.episode_logs = []
        return logs
