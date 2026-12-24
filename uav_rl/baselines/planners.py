"""Classical local-correction baselines: APF, DWA, A*, RRT* and sampling MPC."""
from __future__ import annotations

import heapq
import math
from typing import Dict, List, Optional

import numpy as np

from ..uav import UAVState
from .predict import rollout_sequences


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def _track(env, waypoint: np.ndarray, target_speed: float = 25.0) -> np.ndarray:
    st = env.state
    d = waypoint - st.p
    herr = _wrap(math.atan2(d[1], d[0]) - st.psi)
    hdist = max(math.hypot(d[0], d[1]), 1e-6)
    gamma_des = math.atan2(d[2], hdist)
    turn = np.clip(herr / 0.45, -1.0, 1.0)
    climb = np.clip((gamma_des - st.gamma) / 0.15, -1.0, 1.0)
    speed = np.clip((target_speed - st.V) / 4.0, -1.0, 1.0)
    return np.array([turn, climb, speed], dtype=np.float64)


class BasePlanner:
    name = "base"

    def reset(self) -> None:
        pass

    def _terminal_homing(self, env) -> Optional[np.ndarray]:
        p = env.state.p
        if (p[0] > env.domain["x"][1] - 0.9 or p[0] < env.domain["x"][0] + 0.4
                or abs(p[1]) > env.domain["y"][1] - 0.9 or p[2] > env.domain["z"][1] - 0.6):
            return _track(env, env.goal, target_speed=27.0)
        d = env.goal - p
        dist = float(np.linalg.norm(d))
        if dist < 0.9:
            return _track(env, env.goal, target_speed=21.0)
        if dist > 1.35:
            return None
        ts = np.linspace(0.0, 1.0, 5)[:, None]
        pts = p[None, :] + ts * d[None, :]
        if float(np.max(env.scan.hazard_at(pts))) < 0.42:
            return _track(env, env.goal, target_speed=22.0)
        return None

    def act(self, env) -> np.ndarray:
        raise NotImplementedError


class APFPlanner(BasePlanner):
    name = "apf"

    def __init__(self, k_att: float = 1.0, k_rep: float = 1.15, influence: float = 0.95):
        self.k_att = k_att
        self.k_rep = k_rep
        self.influence = influence
        self.last_action = np.zeros(3)
        self.best_progress = -1e9
        self.stuck = 0

    def reset(self) -> None:
        self.last_action = np.zeros(3)
        self.best_progress = -1e9
        self.stuck = 0

    def act(self, env) -> np.ndarray:
        homing = self._terminal_homing(env)
        if homing is not None:
            return homing
        st = env.state
        goal = env.goal
        att = goal - st.p
        dist_goal = float(np.linalg.norm(att))
        att = att / max(dist_goal, 1e-6)
        pts = env.scan.points.reshape(-1, 3)
        haz = env.scan.hazard.reshape(-1)
        d = pts - st.p[None, :]
        dist = np.linalg.norm(d, axis=1)
        # Only forward hazards create repulsion, which suppresses orbiting.
        forward = np.sum(d * att[None, :], axis=1) > -0.2
        mask = (haz > 0.32) & (dist < 1.5) & (dist > 1e-3) & forward
        rep = np.zeros(3)
        if np.any(mask) and self.stuck < 25:
            w = self.k_rep * (haz[mask] ** 2) * np.exp(-dist[mask] / self.influence) / (dist[mask] ** 2 + 0.06)
            rep = -np.sum((d[mask] / dist[mask, None]) * w[:, None], axis=0)
        tc = float(env.atm.terrain_clearance(st.p[None, :])[0])
        if tc < 0.35:
            rep[2] += 1.0 * (0.35 - tc) / 0.35
        force = self.k_att * att + rep
        if dist_goal < 2.5:
            force = self.k_att * att + 0.25 * rep
        if np.linalg.norm(force) < 1e-6:
            force = att
        h_err = _wrap(math.atan2(force[1], force[0]) - st.psi)
        gamma_des = math.atan2(force[2], max(math.hypot(force[0], force[1]), 1e-6))
        hmax = float(np.max(haz))
        v_target = 19.0 if hmax > 0.55 else 29.0
        raw = np.array(
            [
                np.clip(h_err / 0.55, -1, 1),
                np.clip((gamma_des - st.gamma) / 0.20, -1, 1),
                np.clip((v_target - st.V) / 5.0, -1, 1),
            ]
        )
        action = 0.65 * raw + 0.35 * self.last_action
        self.last_action = action.copy()
        # Detect being trapped in a repulsive local minimum.
        if dist_goal > 2.0:
            if dist_goal < self.best_progress - 0.05:
                self.best_progress = dist_goal
                self.stuck = 0
            else:
                self.stuck += 1
        else:
            self.stuck = 0
        return action


class DWAPlanner(BasePlanner):
    name = "dwa"

    def __init__(self, horizon: int = 8, dt: float = 1.0):
        self.horizon = horizon
        self.dt = dt
        self.last_action = np.zeros(3)
        self.best_dist = 1e9
        self.stuck = 0
        self.escape = 0
        self.turn_grid = [-1.0, -0.5, 0.0, 0.5, 1.0]
        self.climb_grid = [-0.6, 0.0, 0.6]
        self.speed_grid = [-0.6, 0.0, 0.8]

    def reset(self) -> None:
        self.last_action = np.zeros(3)
        self.best_dist = 1e9
        self.stuck = 0
        self.escape = 0

    def act(self, env) -> np.ndarray:
        homing = self._terminal_homing(env)
        if homing is not None:
            return homing
        dist_now = float(np.linalg.norm(env.goal - env.state.p))
        if dist_now < 1.0:
            return _track(env, env.goal, target_speed=21.0)
        if dist_now < self.best_dist - 0.05:
            self.best_dist = dist_now
            self.stuck = 0
        else:
            self.stuck += 1
        if self.stuck > 45:
            self.escape = 30
            self.stuck = 0
        if self.escape > 0:
            self.escape -= 1
        cands = []
        for t in self.turn_grid:
            for c in self.climb_grid:
                for s in self.speed_grid:
                    cands.append([t, c, s])
        # Always include a pure goal-seeking candidate.
        cands.append(_track(env, env.goal, target_speed=26.0).tolist())
        cands = np.asarray(cands, dtype=np.float64)
        seqs = np.repeat(cands[:, None, :], self.horizon, axis=1)
        out = rollout_sequences(env.state, seqs, env.scan, env.atm, dt=self.dt)
        final = out["final"]
        dist_goal = np.linalg.norm(final - env.goal[None, :], axis=1)
        terrain = out["terrain"]
        smooth = np.sum((cands - self.last_action[None, :]) ** 2, axis=1)
        hw = 0.8 if (self.escape > 0 or dist_now < 2.5) else 4.0
        mw = 0.2 if (self.escape > 0 or dist_now < 2.5) else 1.6
        cost = (
            7.0 * dist_goal
            + hw * out["worst_hazard"]
            + mw * out["mean_hazard"]
            - 0.55 * out["progress"]
            + 0.18 * out["action_energy"]
            + 0.22 * smooth
            + np.where(terrain < 0.18, 25.0 + 25.0 * (0.18 - terrain), 0.0)
            - 0.28 * cands[:, 2]
        )
        best = cands[int(np.argmin(cost))]
        self.last_action = best.copy()
        return best


class MPCPlanner(BasePlanner):
    name = "mpc"

    def __init__(self, horizon: int = 8, population: int = 48, elite: int = 10, iterations: int = 2, dt: float = 1.0, seed: int = 12345):
        self.horizon = horizon
        self.population = population
        self.elite = elite
        self.iterations = iterations
        self.dt = dt
        self.rng = np.random.default_rng(seed)
        self.mean = np.zeros((horizon, 3))
        self.std = np.full((horizon, 3), 0.55)
        self.plan: List[np.ndarray] = []
        self.counter = 0

    def reset(self) -> None:
        self.mean = np.zeros((self.horizon, 3))
        self.std = np.full((self.horizon, 3), 0.55)
        self.plan = []
        self.counter = 0
        self.rng = np.random.default_rng(12345)

    def _replan(self, env) -> None:
        best_seq = self.mean.copy()
        for it in range(self.iterations):
            samples = self.mean[None, :, :] + self.std[None, :, :] * self.rng.standard_normal((self.population, self.horizon, 3))
            samples = np.clip(samples, -1.0, 1.0)
            out = rollout_sequences(env.state, samples, env.scan, env.atm, dt=self.dt)
            dist_goal = np.linalg.norm(out["final"] - env.goal[None, :], axis=1)
            # Control-rate penalty within the candidate sequence.
            rate = np.sum(np.diff(samples, axis=1) ** 2, axis=(1, 2)) if self.horizon > 1 else np.zeros(self.population)
            cost = (
                5.0 * dist_goal
                + 7.0 * out["worst_hazard"]
                + 3.0 * out["mean_hazard"]
                - 0.35 * out["progress"]
                + 0.08 * out["action_energy"]
                + 0.15 * rate
                + np.where(out["terrain"] < 0.15, 25.0 + 25.0 * (0.15 - out["terrain"]), 0.0)
            )
            order = np.argsort(cost)
            elite = samples[order[: self.elite]]
            self.mean = 0.7 * self.mean + 0.3 * elite.mean(axis=0)
            self.std = 0.7 * self.std + 0.3 * elite.std(axis=0) + 1e-3
            best_seq = samples[order[0]].copy()
        self.plan = [a.copy() for a in best_seq]
        self.counter = 0

    def act(self, env) -> np.ndarray:
        homing = self._terminal_homing(env)
        if homing is not None:
            return homing
        if self.counter % 2 == 0 or not self.plan:
            self._replan(env)
        action = self.plan[min(self.counter % 2, len(self.plan) - 1)]
        self.counter += 1
        return action


class AStarPlanner(BasePlanner):
    name = "astar"

    def __init__(self, replan_every: int = 20, res_xy: float = 0.30, res_z: float = 0.20, range_xy: float = 3.0, range_z: float = 0.8):
        self.replan_every = replan_every
        self.res_xy = res_xy
        self.res_z = res_z
        self.range_xy = range_xy
        self.range_z = range_z
        self.path: List[np.ndarray] = []
        self.counter = 0

    def reset(self) -> None:
        self.path = []
        self.counter = 0

    def _grid_axes(self, center: np.ndarray):
        nx = int(round(2 * self.range_xy / self.res_xy)) + 1
        nz = int(round(2 * self.range_z / self.res_z)) + 1
        xs = center[0] + np.linspace(-self.range_xy, self.range_xy, nx)
        ys = center[1] + np.linspace(-self.range_xy, self.range_xy, nx)
        zs = center[2] + np.linspace(-self.range_z, self.range_z, nz)
        return xs, ys, zs

    def _replan(self, env) -> None:
        st = env.state
        xs, ys, zs = self._grid_axes(st.p)
        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
        haz = env.scan.hazard_at(pts, max_dist_km=0.5)
        terrain = env.atm.terrain_clearance(pts)
        blocked = (haz > 0.52) | (terrain < 0.14) | (Z.ravel() < 0.08)
        shape = X.shape
        # Start cell.
        start = np.array(
            [
                np.argmin(np.abs(xs - st.p[0])),
                np.argmin(np.abs(ys - st.p[1])),
                np.argmin(np.abs(zs - st.p[2])),
            ]
        )
        # Local goal: up to 3 km toward the global goal.
        d = env.goal - st.p
        dist = np.linalg.norm(d)
        g = st.p + d / max(dist, 1e-6) * min(3.0, dist) if dist > 1e-6 else env.goal.copy()
        goal = np.array(
            [
                np.argmin(np.abs(xs - g[0])),
                np.argmin(np.abs(ys - g[1])),
                np.argmin(np.abs(zs - g[2])),
            ]
        )
        def flat(i, j, k):
            return (i * shape[1] + j) * shape[2] + k
        start_f = flat(*start)
        goal_f = flat(*goal)
        blocked[start_f] = False
        if blocked[goal_f]:
            # Pick nearest unblocked cell to the desired goal.
            dists = np.sum((pts - g[None, :]) ** 2, axis=1)
            dists[blocked] = 1e9
            goal_f = int(np.argmin(dists))
        neighbors = []
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for dk in (-1, 0, 1):
                    if di == 0 and dj == 0 and dk == 0:
                        continue
                    neighbors.append((di, dj, dk, math.sqrt((di * self.res_xy) ** 2 + (dj * self.res_xy) ** 2 + (dk * self.res_z) ** 2)))
        gx, gy, gz = np.unravel_index(goal_f, shape)
        goal_xyz = np.array([xs[gx], ys[gy], zs[gz]])
        open_heap = [(0.0, start_f)]
        g_score = {start_f: 0.0}
        came = {}
        closed = set()
        found = False
        while open_heap:
            _, cur = heapq.heappop(open_heap)
            if cur in closed:
                continue
            closed.add(cur)
            if cur == goal_f:
                found = True
                break
            ci, cj, ck = np.unravel_index(cur, shape)
            xyz = np.array([xs[ci], ys[cj], zs[ck]])
            for di, dj, dk, step in neighbors:
                ni, nj, nk = ci + di, cj + dj, ck + dk
                if not (0 <= ni < shape[0] and 0 <= nj < shape[1] and 0 <= nk < shape[2]):
                    continue
                nf = flat(ni, nj, nk)
                if blocked[nf] or nf in closed:
                    continue
                nxyz = np.array([xs[ni], ys[nj], zs[nk]])
                step_cost = step * (1.0 + 4.0 * float(haz[nf]))
                tentative = g_score[cur] + step_cost
                if tentative < g_score.get(nf, 1e18):
                    g_score[nf] = tentative
                    came[nf] = cur
                    h = float(np.linalg.norm(nxyz - goal_xyz))
                    heapq.heappush(open_heap, (tentative + h, nf))
        if not found:
            self.path = []
            return
        path_idx = [goal_f]
        while path_idx[-1] != start_f and path_idx[-1] in came:
            path_idx.append(came[path_idx[-1]])
        path_idx.reverse()
        pts_path = np.array([pts[i] for i in path_idx])
        # Choose a look-ahead waypoint about 0.8 km along the path.
        acc = 0.0
        wp = pts_path[-1]
        for k in range(1, len(pts_path)):
            acc += np.linalg.norm(pts_path[k] - pts_path[k - 1])
            if acc >= 0.8:
                wp = pts_path[k]
                break
        self.path = [wp]

    def act(self, env) -> np.ndarray:
        homing = self._terminal_homing(env)
        if homing is not None:
            return homing
        if self.counter % self.replan_every == 0 or not self.path:
            self._replan(env)
        self.counter += 1
        if self.path:
            return _track(env, self.path[0], target_speed=30.0)
        d = env.goal - env.state.p
        return _track(env, env.goal, target_speed=30.0)


class RRTStarPlanner(BasePlanner):
    name = "rrtstar"

    def __init__(self, replan_every: int = 30, n_samples: int = 180, step: float = 0.9, range_xy: float = 3.0, range_z: float = 0.7):
        self.replan_every = replan_every
        self.n_samples = n_samples
        self.step = step
        self.range_xy = range_xy
        self.range_z = range_z
        self.rng = np.random.default_rng(12345)
        self.path: List[np.ndarray] = []
        self.counter = 0

    def reset(self) -> None:
        self.path = []
        self.counter = 0
        self.rng = np.random.default_rng(12345)

    def _free(self, env, p: np.ndarray) -> bool:
        if p[2] < 0.08:
            return False
        if float(env.atm.terrain_clearance(p[None, :])[0]) < 0.14:
            return False
        if float(env.scan.hazard_at(p[None, :])[0]) > 0.52:
            return False
        return True

    def _segment_free(self, env, a: np.ndarray, b: np.ndarray) -> bool:
        for t in np.linspace(0.0, 1.0, 5):
            if not self._free(env, a + t * (b - a)):
                return False
        return True

    def _replan(self, env) -> None:
        st = env.state
        d = env.goal - st.p
        dist = np.linalg.norm(d)
        local_goal = st.p + d / max(dist, 1e-6) * min(3.0, dist) if dist > 1e-6 else env.goal.copy()
        lo = np.array([st.p[0] - self.range_xy, st.p[1] - self.range_xy, max(st.p[2] - self.range_z, 0.1)])
        hi = np.array([st.p[0] + self.range_xy, st.p[1] + self.range_xy, st.p[2] + self.range_z])
        nodes = [st.p.copy()]
        parents = [-1]
        costs = [0.0]
        # Goal-biased sampling.
        for k in range(self.n_samples):
            if self.rng.random() < 0.22:
                sample = local_goal + self.rng.normal(0, 0.15, size=3)
            else:
                sample = self.rng.uniform(lo, hi)
            sample[2] = np.clip(sample[2], 0.1, 5.0)
            nodes_arr = np.asarray(nodes)
            nearest = int(np.argmin(np.linalg.norm(nodes_arr - sample[None, :], axis=1)))
            direction = sample - nodes[nearest]
            n = np.linalg.norm(direction)
            if n < 1e-6:
                continue
            new_node = nodes[nearest] + direction / n * min(self.step, n)
            if not self._segment_free(env, nodes[nearest], new_node):
                continue
            near = [i for i, p in enumerate(nodes) if np.linalg.norm(p - new_node) < 1.3]
            best_parent = nearest
            best_cost = costs[nearest] + np.linalg.norm(new_node - nodes[nearest])
            for i in near:
                c = costs[i] + np.linalg.norm(new_node - nodes[i])
                if c < best_cost and self._segment_free(env, nodes[i], new_node):
                    best_parent = i
                    best_cost = c
            nodes.append(new_node)
            parents.append(best_parent)
            costs.append(best_cost)
            idx_new = len(nodes) - 1
            for i in near:
                c = best_cost + np.linalg.norm(nodes[i] - new_node)
                if c < costs[i] and self._segment_free(env, new_node, nodes[i]):
                    parents[i] = idx_new
                    costs[i] = c
        nodes_arr = np.asarray(nodes)
        goal_dist = np.linalg.norm(nodes_arr - local_goal[None, :], axis=1)
        cand = np.where(goal_dist < 1.0)[0]
        if len(cand) == 0:
            self.path = []
            return
        best = int(cand[np.argmin(np.asarray(costs)[cand])])
        path = [best]
        while parents[path[-1]] != -1:
            path.append(parents[path[-1]])
        path.reverse()
        pts = np.asarray([nodes[i] for i in path])
        # Greedy line-of-sight simplification.
        simple = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not self._segment_free(env, pts[i], pts[j]):
                j -= 1
            simple.append(pts[j])
            i = j
        self.path = simple

    def act(self, env) -> np.ndarray:
        homing = self._terminal_homing(env)
        if homing is not None:
            return homing
        if self.counter % self.replan_every == 0 or not self.path:
            self._replan(env)
        self.counter += 1
        if len(self.path) > 1:
            return _track(env, self.path[1], target_speed=30.0)
        if self.path:
            return _track(env, self.path[0], target_speed=30.0)
        return _track(env, env.goal, target_speed=30.0)
