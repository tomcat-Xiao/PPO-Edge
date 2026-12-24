"""Hazard-Aware Constrained PPO (HAC-PPO) and the vanilla PPO baseline.

HAC-PPO differs from ordinary PPO in four coupled mechanisms:
  1. a constrained MDP objective with a learned cost critic and an adaptive
     Lagrange multiplier on hazard exposure;
  2. a one-step safety projection / recovery layer applied at execution;
  3. an explicit action-smoothness regulariser on consecutive policy means;
  4. a lightweight weather encoder over the onboard forward-sensor tensor.
"""
from __future__ import annotations

import copy
import csv
import json
import os
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from ..config import load_config, resolve_output_dir, save_config
from ..env import UAVLocalCorrectionEnv
from ..seeding import set_global_seed
from .networks import ActorCritic, count_macs, count_parameters
from .vec_env import VecEnv


@dataclass
class Variant:
    name: str
    use_shield: bool
    use_lagrangian: bool
    smooth_coef: float
    weather_encoder: bool
    hidden: int = 256
    description: str = ""
    use_cvar: bool = False
    use_predictor: bool = False
    use_dr: bool = False


HAC_KW = dict(use_cvar=True, use_predictor=True, use_dr=True)

VARIANTS: Dict[str, Variant] = {
    "hac_ppo": Variant("hac_ppo", True, True, 0.25, True, 256, "full HAC-PPO", **HAC_KW),
    "ppo": Variant("ppo", False, False, 0.0, True, 256, "vanilla PPO"),
    "ppo_shield": Variant("ppo_shield", True, False, 0.0, True, 256, "PPO + the same safety layer"),
    # Isolates the algorithm itself: identical shield, observations, predictor
    # input dimension and forecast pre-training, but no Lagrangian/CVaR/DR.
    "ppo_shield_pred": Variant(
        "ppo_shield_pred", True, False, 0.0, True, 256, "PPO + shield + same hazard predictor", False, True, False
    ),
    "no_shield": Variant("no_shield", False, True, 0.25, True, 256, "HAC-PPO without safety layer", **HAC_KW),
    "no_smooth": Variant("no_smooth", True, True, 0.0, True, 256, "HAC-PPO without smoothness regulariser", **HAC_KW),
    "no_weather": Variant("no_weather", True, True, 0.25, False, 256, "HAC-PPO with flat sensor MLP", **HAC_KW),
    "no_lagrangian": Variant("no_lagrangian", True, False, 0.25, True, 256, "HAC-PPO without cost constraint", **HAC_KW),
    "small": Variant("small", True, True, 0.25, True, 64, "lightweight HAC-PPO (hidden=64)", **HAC_KW),
    "no_cvar": Variant("no_cvar", True, True, 0.25, True, 256, "HAC-PPO without CVaR tail cost", False, True, True),
    "no_predictor": Variant("no_predictor", True, True, 0.25, True, 256, "HAC-PPO without forecast", True, False, True),
    "no_dr": Variant("no_dr", True, True, 0.25, True, 256, "HAC-PPO without domain randomisation", True, True, False),
}


class RolloutBuffer:
    def __init__(self, n_steps: int, n_envs: int, weather_shape: Tuple[int, ...], state_dim: int, hist_len: int = 5):
        self.T = n_steps
        self.N = n_envs
        self.weather = np.zeros((n_steps, n_envs, *weather_shape), dtype=np.float32)
        self.state = np.zeros((n_steps, n_envs, state_dim), dtype=np.float32)
        self.prev_weather = np.zeros_like(self.weather)
        self.prev_state = np.zeros_like(self.state)
        self.weather_hist = np.zeros((n_steps, n_envs, hist_len, *weather_shape), dtype=np.float32)
        self.prev_weather_hist = np.zeros_like(self.weather_hist)
        self.actions = np.zeros((n_steps, n_envs, 3), dtype=np.float32)
        self.logp = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.values = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.cost_values = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.rewards = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.costs = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.dones = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.timeouts = np.zeros((n_steps, n_envs), dtype=np.float32)


def _gae(rewards, values, dones, last_value, gamma, lam):
    T, N = rewards.shape
    adv = np.zeros_like(rewards)
    last = np.zeros(N, dtype=np.float32)
    for t in reversed(range(T)):
        if t == T - 1:
            next_v = last_value
        else:
            next_v = values[t + 1]
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_v * nonterminal - values[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    return adv


def _to_tensor(obs: Dict[str, np.ndarray], device: torch.device):
    return (
        torch.as_tensor(obs["weather"], dtype=torch.float32, device=device),
        torch.as_tensor(obs["state"], dtype=torch.float32, device=device),
    )


def make_variant_config(cfg: Dict[str, Any], variant: Variant) -> Dict[str, Any]:
    out = copy.deepcopy(cfg)
    out["rl"]["use_shield"] = bool(variant.use_shield)
    out["rl"]["smooth_coef"] = float(variant.smooth_coef)
    out["edge"]["weather_encoder"] = bool(variant.weather_encoder)
    out["edge"]["hidden"] = int(variant.hidden)
    out["rl"]["weather_encoder"] = bool(variant.weather_encoder)
    out["rl"]["hidden"] = int(variant.hidden)
    out["rl"]["cvar_coef"] = float(cfg["rl"].get("cvar_coef", 0.5)) if variant.use_cvar else 0.0
    out["rl"]["predictor"] = bool(variant.use_predictor)
    out["rl"]["domain_randomization"] = bool(variant.use_dr)
    out["edge"]["predictor"] = bool(variant.use_predictor)
    # Actuator rate limiting, terrain envelope and terminal homing are
    # platform-level capabilities shared by every learned policy, so that the
    # comparison isolates the hazard-aware mechanisms rather than low-level
    # flyability.
    out["rl"]["rate_limit"] = True
    out["rl"]["envelope"] = True
    out["rl"]["recovery"] = True
    if variant.smooth_coef <= 0:
        out["reward"]["smooth_penalty"] = 0.0
    return out


def build_model(cfg: Dict[str, Any], variant: Variant, device: torch.device) -> ActorCritic:
    extra_dim = int(cfg["rl"].get("predictor_out", 108)) if variant.use_predictor else 0
    model = ActorCritic(
        state_dim=27,
        hidden=variant.hidden,
        use_weather_encoder=variant.weather_encoder,
        extra_dim=extra_dim,
        use_predictor=variant.use_predictor,
        predictor_hidden=int(cfg["rl"].get("predictor_hidden", 48)),
    )
    return model.to(device)


def predict_action(
    model: ActorCritic,
    obs: Dict[str, np.ndarray],
    device: torch.device,
    deterministic: bool = True,
) -> np.ndarray:
    weather = torch.as_tensor(obs["weather"], dtype=torch.float32, device=device).unsqueeze(0)
    state = torch.as_tensor(obs["state"], dtype=torch.float32, device=device).unsqueeze(0)
    hist = None
    if obs.get("weather_hist") is not None and getattr(model, "predictor", None) is not None:
        hist = torch.as_tensor(obs["weather_hist"], dtype=torch.float32, device=device).unsqueeze(0)
    action, _, _, _ = model.act(weather, state, hist=hist, deterministic=deterministic)
    return action.detach().cpu().numpy()[0]


def load_policy(path: str | os.PathLike, device: torch.device = torch.device("cpu")) -> Tuple[ActorCritic, Dict[str, Any]]:
    ckpt = torch.load(str(path), map_location=device)
    variant = Variant(**ckpt["variant"])
    extra_dim = int(ckpt.get("predictor_out", 0)) if variant.use_predictor else 0
    model = ActorCritic(
        state_dim=27,
        hidden=variant.hidden,
        use_weather_encoder=variant.weather_encoder,
        extra_dim=extra_dim,
        use_predictor=variant.use_predictor,
        predictor_hidden=int(ckpt.get("cfg", {}).get("rl", {}).get("predictor_hidden", 48)),
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model, ckpt


def quantize_policy(model: ActorCritic) -> ActorCritic:
    """Dynamic INT8 quantization of Linear layers (CPU deployment)."""
    q = torch.quantization.quantize_dynamic(model.cpu().eval(), {nn.Linear}, dtype=torch.qint8)
    return q


def pretrain_predictor(
    model: ActorCritic,
    vec: VecEnv,
    cfg: Dict[str, Any],
    device: torch.device,
    seed: int = 1234,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Supervised pre-training of the GRU forecast on training-distribution rollouts.

    Random actions are used to cover the sensor history; the predictor then
    regresses the next scan's hazard rings.  It is frozen afterwards so the PPO
    update sees a stable short-horizon forecast.
    """
    assert model.predictor is not None
    rl = cfg["rl"]
    steps = int(rl.get("predictor_pretrain_steps", 600))
    iters = int(rl.get("predictor_pretrain_iters", 300))
    max_samples = 4096
    rng = np.random.default_rng(seed)
    obs = vec.reset()
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    for _ in range(steps):
        acts = rng.uniform(-0.6, 0.6, size=(vec.n_envs, 3))
        nxt, _, dones, _, _ = vec.step(acts)
        if len(xs) < max_samples:
            for i in range(vec.n_envs):
                if not bool(dones[i]):
                    xs.append(np.asarray(obs["weather_hist"][i], dtype=np.float32))
                    ys.append(np.asarray(nxt["weather"][i, :4], dtype=np.float32).reshape(-1))
        obs = nxt
    vec.dump_logs()
    if len(xs) < 8:
        return {"predictor_samples": len(xs), "predictor_loss": float("nan")}
    X = torch.as_tensor(np.stack(xs[:max_samples]), dtype=torch.float32, device=device)
    Y = torch.as_tensor(np.stack(ys[:max_samples]), dtype=torch.float32, device=device)
    opt = optim.Adam(model.predictor.parameters(), lr=1e-3)
    model.predictor.train()
    losses: List[float] = []
    bs = min(256, len(X))
    for _ in range(iters):
        idx = torch.randint(0, len(X), (bs,), device=device)
        loss = F.mse_loss(model.predictor(X[idx]), Y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    # Frozen in effect: all forecast inputs are produced under torch.no_grad(),
    # so PPO never back-propagates into the predictor.
    model.predictor.eval()
    out = {
        "predictor_samples": int(len(X)),
        "predictor_loss": float(np.mean(losses[-20:])) if losses else float("nan"),
        "predictor_iters": iters,
    }
    if verbose:
        print(f"[predictor] samples={out['predictor_samples']} loss={out['predictor_loss']:.5f}")
    return out


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_ppo(
    cfg: Dict[str, Any],
    variant_name: str,
    seed: int,
    total_timesteps: Optional[int] = None,
    output_dir: Optional[str | os.PathLike] = None,
    eval_interval: int = 25000,
    verbose: bool = True,
) -> Dict[str, Any]:
    variant = VARIANTS[variant_name]
    vcfg = make_variant_config(cfg, variant)
    rl = vcfg["rl"]
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    total_timesteps = int(total_timesteps or rl["total_timesteps"])
    n_envs = int(rl["n_envs"])
    rollout_steps = int(rl["rollout_steps"])
    device = torch.device(rl.get("device", "cpu"))
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
    set_global_seed(seed)

    out_dir = Path(output_dir) if output_dir is not None else resolve_output_dir(vcfg, "checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{variant_name}_seed{seed}"
    save_config(vcfg, out_dir / f"config_{tag}.yaml")

    vec = VecEnv(
        vcfg,
        n_envs=n_envs,
        seed=seed,
        split="train",
        use_shield=variant.use_shield,
        control_dt=vcfg["domain"]["control_dt"],
    )
    model = build_model(vcfg, variant, device)
    optimizer = optim.Adam(model.parameters(), lr=float(rl["lr"]), eps=1e-5)
    hist_len = int(rl.get("predictor_history", 5))
    buffer = RolloutBuffer(rollout_steps, n_envs, (8, 3, 9), 27, hist_len=hist_len)

    predictor_stats: Dict[str, Any] = {}
    if variant.use_predictor:
        predictor_stats = pretrain_predictor(model, vec, vcfg, device, verbose=verbose)
        # Re-start the environment after the data-collection rollouts.
        obs = vec.reset()

    curriculum_on = bool(rl.get("curriculum", False))
    curriculum_start = float(rl.get("curriculum_start", 0.45))
    curriculum_fraction = float(rl.get("curriculum_fraction", 0.60))
    if not variant.use_predictor:
        obs = vec.reset()
    prev_obs = {k: v.copy() for k, v in obs.items()}
    lam = float(rl["lagrangian_init"]) if variant.use_lagrangian else 0.0
    n_iter = max(1, total_timesteps // (n_envs * rollout_steps))
    episode_log_rows: List[Dict[str, Any]] = []
    iter_rows: List[Dict[str, Any]] = []
    eval_rows: List[Dict[str, Any]] = []
    global_step = 0
    last_eval_step = -1
    t_start = time.time()

    for it in range(n_iter):
        if curriculum_on:
            ramp_end = max(1, int(round(n_iter * curriculum_fraction)))
            frac = min(1.0, it / float(ramp_end))
            vec.set_difficulty(curriculum_start + (1.0 - curriculum_start) * frac)
        # Periodic deterministic evaluation for convergence curves.
        if global_step >= last_eval_step + eval_interval or it == 0:
            rows = evaluate_model(
                model,
                vcfg,
                variant,
                seeds=[9001, 9002, 9003],
                split="val",
                episodes_per_seed=1,
                device=device,
                shield=variant.use_shield,
            )
            for r in rows:
                r.update({"step": global_step, "iteration": it, "variant": variant_name, "seed": seed})
            eval_rows.extend(rows)
            last_eval_step = global_step
        for t in range(rollout_steps):
            weather_t, state_t = _to_tensor(obs, device)
            hist_t = None
            if variant.use_predictor:
                hist_t = torch.as_tensor(obs["weather_hist"], dtype=torch.float32, device=device)
            with torch.no_grad():
                action, logp, value, cost_value = model.act(weather_t, state_t, hist=hist_t, deterministic=False)
            actions_np = action.detach().cpu().numpy()
            next_obs, rewards, dones, timeouts, infos = vec.step(actions_np)
            buffer.weather[t] = obs["weather"]
            buffer.state[t] = obs["state"]
            buffer.prev_weather[t] = prev_obs["weather"]
            buffer.prev_state[t] = prev_obs["state"]
            if variant.use_predictor:
                buffer.weather_hist[t] = obs["weather_hist"]
                buffer.prev_weather_hist[t] = prev_obs["weather_hist"]
            buffer.actions[t] = actions_np
            buffer.logp[t] = logp.detach().cpu().numpy()
            buffer.values[t] = value.detach().cpu().numpy()
            buffer.cost_values[t] = cost_value.detach().cpu().numpy()
            buffer.rewards[t] = rewards * 0.1
            buffer.costs[t] = np.array([float(inf.get("cost", 0.0)) for inf in infos], dtype=np.float32)
            buffer.dones[t] = dones.astype(np.float32)
            buffer.timeouts[t] = timeouts.astype(np.float32)
            prev_obs = {k: v.copy() for k, v in next_obs.items()}
            obs = next_obs
            global_step += n_envs

        with torch.no_grad():
            w_last, s_last = _to_tensor(obs, device)
            _, last_v, last_cv = model.forward(w_last, s_last)

        adv_r = _gae(
            buffer.rewards,
            buffer.values,
            buffer.dones,
            last_v.detach().cpu().numpy(),
            float(rl["gamma"]),
            float(rl["gae_lambda"]),
        )
        ret_r = adv_r + buffer.values
        adv_c = _gae(
            buffer.costs * 0.1,
            buffer.cost_values,
            buffer.dones,
            last_cv.detach().cpu().numpy(),
            float(rl["gamma"]),
            float(rl["gae_lambda"]),
        )
        ret_c = adv_c + buffer.cost_values

        mean_cost = float(buffer.costs.mean())
        if variant.use_lagrangian:
            lam = float(np.clip(lam + float(rl["lagrangian_lr"]) * (mean_cost - float(rl["cost_limit"])), 0.0, float(rl["lagrangian_max"])))

        # Flatten and normalise advantages separately.
        def _flat(x):
            return torch.as_tensor(x.reshape(-1, *x.shape[2:]), dtype=torch.float32, device=device)

        b_w = _flat(buffer.weather)
        b_s = _flat(buffer.state)
        b_pw = _flat(buffer.prev_weather)
        b_ps = _flat(buffer.prev_state)
        b_a = _flat(buffer.actions)
        b_pred = None
        b_prev_pred = None
        if variant.use_predictor:
            with torch.no_grad():
                b_pred = model.predict_hist(_flat(buffer.weather_hist))
                b_prev_pred = model.predict_hist(_flat(buffer.prev_weather_hist))
        b_logp = _flat(buffer.logp)
        b_adv_r = _flat(adv_r)
        b_adv_c = _flat(adv_c)
        b_ret_r = _flat(ret_r)
        b_ret_c = _flat(ret_c)
        b_adv_r = (b_adv_r - b_adv_r.mean()) / (b_adv_r.std() + 1e-8)
        b_adv_c = (b_adv_c - b_adv_c.mean()) / (b_adv_c.std() + 1e-8)
        b_adv = b_adv_r - lam * b_adv_c
        n_samples = b_w.shape[0]
        mb = min(int(rl["minibatch"]), n_samples)
        smooth_coef = float(variant.smooth_coef)
        ent_coef = float(rl["entropy_coef"])
        vf_coef = float(rl["value_coef"])
        cvf_coef = float(rl["cost_value_coef"])

        last_stats = {}
        for epoch in range(int(rl["epochs"])):
            perm = torch.randperm(n_samples, device=device)
            for start in range(0, n_samples, mb):
                idx = perm[start : start + mb]
                extra = b_pred[idx] if b_pred is not None else None
                extra_prev = b_prev_pred[idx] if b_prev_pred is not None else None
                logp, entropy, v, cv, mu = model.evaluate_actions(b_w[idx], b_s[idx], b_a[idx], extra=extra)
                ratio = torch.exp(logp - b_logp[idx])
                surr1 = ratio * b_adv[idx]
                surr2 = torch.clamp(ratio, 1.0 - float(rl["clip_ratio"]), 1.0 + float(rl["clip_ratio"])) * b_adv[idx]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = 0.5 * ((v - b_ret_r[idx]) ** 2).mean()
                cost_value_loss = 0.5 * ((cv - b_ret_c[idx]) ** 2).mean()
                if smooth_coef > 0:
                    mu_prev = model.forward(b_pw[idx], b_ps[idx], extra=extra_prev)[0]
                    smooth_loss = ((mu - mu_prev) ** 2).mean()
                else:
                    smooth_loss = torch.zeros((), device=device)
                loss = (
                    policy_loss
                    + vf_coef * value_loss
                    + cvf_coef * cost_value_loss
                    + smooth_coef * smooth_loss
                    - ent_coef * entropy.mean()
                )
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), float(rl["max_grad_norm"]))
                optimizer.step()
                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - (logp - b_logp[idx])).mean().item())
                    clip_frac = float((torch.abs(ratio - 1.0) > float(rl["clip_ratio"])).float().mean().item())
                last_stats = {
                    "policy_loss": float(policy_loss.item()),
                    "value_loss": float(value_loss.item()),
                    "cost_value_loss": float(cost_value_loss.item()),
                    "smooth_loss": float(smooth_loss.item()),
                    "entropy": float(entropy.mean().item()),
                    "approx_kl": approx_kl,
                    "clip_frac": clip_frac,
                }
        for row in vec.dump_logs():
            row.update({"step": global_step, "iteration": it, "variant": variant_name, "seed": seed})
            episode_log_rows.append(row)
        iter_rows.append(
            {
                "iteration": it,
                "step": global_step,
                "lambda": lam,
                "mean_cost": mean_cost,
                "return_raw": float(np.mean([r["train_return"] for r in episode_log_rows[-5:]])) if episode_log_rows else np.nan,
                "success_rate_recent": float(np.mean([r["success"] for r in episode_log_rows[-20:]])) if episode_log_rows else np.nan,
                "shield_rate_recent": float(np.mean([r["train_shield_rate"] for r in episode_log_rows[-20:]])) if episode_log_rows else np.nan,
                **last_stats,
            }
        )
        if verbose and it % 10 == 0:
            print(
                f"[{variant_name} seed={seed}] it={it} step={global_step} "
                f"cost={mean_cost:.3f} lam={lam:.3f} eps={len(episode_log_rows)} "
                f"wall={time.time()-t_start:.0f}s"
            )

    # Final evaluation.
    rows = evaluate_model(
        model,
        vcfg,
        variant,
        seeds=[9001, 9002, 9003, 9004, 9005],
        split="test_id",
        episodes_per_seed=2,
        device=device,
        shield=variant.use_shield,
    )
    for r in rows:
        r.update({"step": global_step, "iteration": n_iter, "variant": variant_name, "seed": seed})
    eval_rows.extend(rows)

    ckpt = {
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "variant": asdict(variant),
        "cfg": vcfg,
        "seed": seed,
        "total_timesteps": global_step,
        "lambda": lam,
        "parameter_count": count_parameters(model),
        "macs": count_macs(model),
        "predictor_out": int(vcfg["rl"].get("predictor_out", 0)) if variant.use_predictor else 0,
        "predictor_params": int(sum(p.numel() for p in model.predictor.parameters())) if model.predictor is not None else 0,
        **predictor_stats,
    }
    torch.save(ckpt, out_dir / f"model_{tag}.pt")

    _write_csv(out_dir / f"train_iter_{tag}.csv", iter_rows)
    _write_csv(out_dir / f"train_episodes_{tag}.csv", episode_log_rows)
    _write_csv(out_dir / f"train_eval_{tag}.csv", eval_rows)
    summary = {
        "variant": variant_name,
        "seed": seed,
        "steps": global_step,
        "lambda": lam,
        "wall_time_s": time.time() - t_start,
        "parameter_count": count_parameters(model),
        "macs": count_macs(model),
        "episodes": len(episode_log_rows),
        "last_success_rate": float(np.mean([r["success"] for r in episode_log_rows[-50:]])) if episode_log_rows else 0.0,
        "last_cost_mean": float(np.mean([r["train_cost_mean"] for r in episode_log_rows[-50:]])) if episode_log_rows else 0.0,
        **predictor_stats,
    }
    with open(out_dir / f"summary_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = sorted({k for r in rows for k in r.keys() if k != "trajectory"})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in keys})


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate_model(
    model: ActorCritic,
    cfg: Dict[str, Any],
    variant: Variant,
    seeds: List[int],
    split: str = "test_id",
    episodes_per_seed: int = 10,
    device: torch.device = torch.device("cpu"),
    shield: bool = True,
    collect_trajectory: bool = False,
    injected_latency_ms: float = 0.0,
    control_dt: Optional[float] = None,
    sensor_noise_scale: float = 1.0,
) -> List[Dict[str, Any]]:
    model.eval()
    env = UAVLocalCorrectionEnv(
        cfg,
        split=split,
        seed=int(seeds[0]),
        use_shield=shield,
        control_dt=control_dt,
        injected_latency_ms=injected_latency_ms,
        sensor_noise_scale=sensor_noise_scale,
        domain_randomization=False,
    )
    from ..evaluation import scenario_seed_for

    rows: List[Dict[str, Any]] = []
    for seed in seeds:
        for ep in range(episodes_per_seed):
            scenario_seed = scenario_seed_for(seed, ep, split)
            obs, info = env.reset(seed=int(seed), scenario_seed=scenario_seed, split=split)
            done = False
            total_r = 0.0
            t0 = time.perf_counter()
            action_times = []
            while not done:
                ta = time.perf_counter()
                action = predict_action(model, obs, device, deterministic=True)
                action_times.append(time.perf_counter() - ta)
                obs, r, terminated, truncated, info = env.step(action)
                total_r += float(r)
                done = bool(terminated or truncated)
            ep_metrics = dict(info.get("episode", {}))
            traj = ep_metrics.pop("trajectory", None)
            ep_metrics.update(
                {
                    "method": variant.name,
                    "seed": int(seed),
                    "episode": int(ep),
                    "return": float(total_r),
                    "wall_time_s": time.perf_counter() - t0,
                    "action_time_mean_ms": 1000.0 * float(np.mean(action_times)) if action_times else np.nan,
                    "action_time_p95_ms": 1000.0 * float(np.percentile(action_times, 95)) if action_times else np.nan,
                    "split": split,
                    "scenario_summary": json.dumps(env.atm.summary(), sort_keys=True),
                }
            )
            if collect_trajectory and traj is not None:
                ep_metrics["trajectory"] = traj
            rows.append(ep_metrics)
    return rows
