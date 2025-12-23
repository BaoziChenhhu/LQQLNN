# -*- coding: utf-8 -*-
"""
QuadrotorEnv — 19-dim observation (checkpoint-compatible)

Observation (19):
    [0:12]  base_state  = [x,y,z, vx,vy,vz, roll,pitch,yaw, p,q,r]
    [12:16] last_action = last motor commands (4)
    [16:19] i_err       = integral of position error (x,y,z)

Action (4):
    motor commands in [0, 1] (normalized throttle)

This file is designed to be stable for SB3/SB3-Contrib checkpoints.
It also includes an optional VecEnv helper `make_vec_env_quad()` for training/resume scripts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any

import numpy as np

# Prefer gymnasium; fallback to gym
try:
    import gymnasium as gym
    from gymnasium import spaces
except Exception:  # pragma: no cover
    import gym
    from gym import spaces


def _np3(x: Optional[Tuple[float, float, float]], default: Tuple[float, float, float]) -> np.ndarray:
    if x is None:
        x = default
    return np.asarray(x, dtype=np.float32)


@dataclass
class QuadParams:
    # Physics-ish (simplified)
    dt: float = 0.02
    g: float = 9.81
    mass: float = 1.0

    # Action to thrust mapping (very simplified)
    thrust_per_motor: float = 5.0  # N at action=1.0

    # Safety / termination
    max_dist: float = 5.0
    max_tilt_deg: float = 60.0
    min_z: float = -2.0
    max_z: float = 6.0

    # Reward shaping
    w_pos: float = 1.0
    w_vel: float = 0.1
    w_att: float = 0.05
    w_act: float = 0.01
    crash_penalty: float = 50.0

    # Integral error
    i_err_clip: float = 2.0


class QuadrotorEnv(gym.Env):
    """
    Minimal quadrotor hover environment.

    Key requirement: keep obs_dim=19 and action_dim=4 stable across resume.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        dt: float = 0.02,
        max_steps: int = 1000,
        enable_time_limit: bool = True,
        wind_target: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        wind_noise_std: float = 0.02,
        wind_filter_gain: float = 0.05,
        random_wind_target: bool = False,
        seed: int = 0,
        **_ignored: Any,
    ):
        super().__init__()

        self.params = QuadParams(dt=dt)
        self.max_steps = int(max_steps)
        self.enable_time_limit = bool(enable_time_limit)

        self.wind_target = _np3(wind_target, (0.0, 0.0, 0.0))
        self.wind_noise_std = float(wind_noise_std)
        self.wind_filter_gain = float(wind_filter_gain)
        self.random_wind_target = bool(random_wind_target)

        self.np_random = np.random.RandomState(int(seed))
        self._seed = int(seed)

        # Spaces
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(19,), dtype=np.float32)

        # Internal state: [x,y,z, vx,vy,vz, roll,pitch,yaw, p,q,r]
        self.state = np.zeros(12, dtype=np.float32)
        self.last_action = np.zeros(4, dtype=np.float32)
        self.i_err = np.zeros(3, dtype=np.float32)

        # Wind force (world frame)
        self.wind_force = np.zeros(3, dtype=np.float32)

        self.current_step = 0

        # Targets (hover at origin, z=1)
        self.target_pos = np.array([0.0, 0.0, 1.0], dtype=np.float32)

        # Derived
        self.max_tilt_rad = float(self.params.max_tilt_deg) * math.pi / 180.0
        self.max_dist = float(self.params.max_dist)
        self.min_z = float(self.params.min_z)
        self.max_z = float(self.params.max_z)
        self.crash_penalty = float(self.params.crash_penalty)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self.np_random = np.random.RandomState(int(seed))
            self._seed = int(seed)

        self.current_step = 0

        # Start near hover point
        self.state[:] = 0.0
        self.state[2] = 1.0  # z
        self.last_action[:] = 0.0
        self.i_err[:] = 0.0

        self.wind_force[:] = 0.0

        if self.random_wind_target:
            # small random wind target per episode
            self.wind_target = self.np_random.normal(loc=0.0, scale=0.02, size=(3,)).astype(np.float32)

        obs = self._get_obs()
        info = {}
        return obs, info

    def _get_obs(self) -> np.ndarray:
        obs = np.concatenate([self.state, self.last_action, self.i_err], axis=0).astype(np.float32)
        return obs

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float32).reshape(4,)
        action = np.clip(action, 0.0, 1.0)

        self.current_step += 1

        # Unpack state
        x, y, z, vx, vy, vz, roll, pitch, yaw, p, q, r = self.state.tolist()

        # Wind update (low-pass to target + noise)
        noise = self.np_random.normal(loc=0.0, scale=self.wind_noise_std, size=(3,)).astype(np.float32)
        self.wind_force = (1.0 - self.wind_filter_gain) * self.wind_force + self.wind_filter_gain * (self.wind_target + noise)

        # Simplified thrust -> acceleration (world z only, ignore yaw coupling)
        total_thrust = float(np.sum(action)) * self.params.thrust_per_motor  # N
        az = (total_thrust / self.params.mass) - self.params.g

        # Add wind as acceleration (very simplified)
        ax = float(self.wind_force[0])
        ay = float(self.wind_force[1])
        az = az + float(self.wind_force[2])

        dt = self.params.dt

        # Integrate velocities
        vx = vx + ax * dt
        vy = vy + ay * dt
        vz = vz + az * dt

        # Integrate positions
        x = x + vx * dt
        y = y + vy * dt
        z = z + vz * dt

        # Attitude dynamics (very simplified damped)
        roll = 0.98 * roll + 0.02 * float(self.np_random.normal(0.0, 0.01))
        pitch = 0.98 * pitch + 0.02 * float(self.np_random.normal(0.0, 0.01))
        yaw = 0.995 * yaw

        p = 0.95 * p
        q = 0.95 * q
        r = 0.95 * r

        self.state[:] = np.array([x, y, z, vx, vy, vz, roll, pitch, yaw, p, q, r], dtype=np.float32)

        # Tracking error
        pos = np.array([x, y, z], dtype=np.float32)
        vel = np.array([vx, vy, vz], dtype=np.float32)
        pos_err = pos - self.target_pos

        # Integral error (clip)
        self.i_err += pos_err * dt
        self.i_err = np.clip(self.i_err, -self.params.i_err_clip, self.params.i_err_clip)

        # Reward
        dist = float(np.linalg.norm(pos_err))
        vel_norm = float(np.linalg.norm(vel))
        att_norm = float(np.linalg.norm([roll, pitch]))
        act_pen = float(np.mean(np.square(action)))

        reward = 0.0
        reward -= self.params.w_pos * dist
        reward -= self.params.w_vel * vel_norm
        reward -= self.params.w_att * att_norm
        reward -= self.params.w_act * act_pen

        # Termination / truncation + reason
        terminated = False
        truncated = False
        crash_reasons = []

        # Crash / safety termination (keep reason(s) for debugging)
        if dist > self.max_dist:
            terminated = True
            reward -= self.crash_penalty
            crash_reasons.append("DIST")
        elif abs(roll) > self.max_tilt_rad or abs(pitch) > self.max_tilt_rad:
            terminated = True
            reward -= self.crash_penalty
            crash_reasons.append("TILT")

        if (z < self.min_z) or (z > self.max_z):
            terminated = True
            reward -= self.crash_penalty
            crash_reasons.append("Z_BOUNDS")

        # IMPORTANT: always enforce time horizon by max_steps (keeps training/eval well-defined)
        if self.current_step >= self.max_steps:
            truncated = True

        is_success = bool(truncated and (not terminated))

        info = {
            "dist": dist,
            "wind_force": self.wind_force.copy(),
            "wind_target": self.wind_target.copy(),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "is_success": is_success,
        }
        if terminated:
            info["crash_reason"] = "+".join(crash_reasons) if crash_reasons else "UNKNOWN"

        self.last_action[:] = action
        obs = self._get_obs()
        return obs, float(reward), bool(terminated), bool(truncated), info


# ======================================================================================
# VecEnv helper (for training / resume scripts)
# ======================================================================================
from typing import Any as _Any, Dict as _Dict, Optional as _Optional


def make_vec_env_quad(
    n_envs: int = 1,
    seed: int = 0,
    env_kwargs: _Optional[_Dict[str, _Any]] = None,
    monitor_dir: _Optional[str] = None,
    use_subproc: bool = False,
    vecnormalize_path: _Optional[str] = None,
    vecnorm_path: _Optional[str] = None,
    training: bool = True,
    scenario: _Optional[str] = None,
    phase: _Optional[str] = None,
    **_ignored: _Any,
):
    """
    Create a Stable-Baselines3 VecEnv around QuadrotorEnv.

    Notes
    -----
    - `scenario` / `phase` are accepted for backward compatibility with older scripts,
      but the environment behavior is controlled by `env_kwargs`.
    - `vecnormalize_path` and `vecnorm_path` are treated as aliases.
    """
    # Local import: keep quad_env.py usable without SB3 installed (e.g., for pure env tests)
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

    env_kwargs = dict(env_kwargs or {})

    # Compatibility-only args
    _ = (scenario, phase)

    def _make_thunk(rank: int):
        def _thunk():
            kw = dict(env_kwargs)
            kw["seed"] = seed + rank  # 强制覆盖，避免 env_kwargs 里也有 seed 导致重复传参
            env = QuadrotorEnv(**kw)
            if monitor_dir is not None:
                import os
                os.makedirs(monitor_dir, exist_ok=True)
                env = Monitor(env, filename=os.path.join(monitor_dir, f"monitor_{rank}.csv"))
            else:
                env = Monitor(env)
            return env

        return _thunk

    env_fns = [_make_thunk(i) for i in range(int(n_envs))]

    if use_subproc and n_envs > 1:
        venv = SubprocVecEnv(env_fns)
    else:
        venv = DummyVecEnv(env_fns)

    # VecNormalize (load if path exists)
    vn_path = vecnormalize_path or vecnorm_path
    if vn_path:
        import os

        if os.path.isfile(vn_path):
            venv = VecNormalize.load(vn_path, venv)
        else:
            venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0)
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0)

    venv.training = bool(training)
    venv.norm_reward = False
    return venv

# Callback: KPI logging + periodic eval + checkpointing
# ======================================================================================

import os
import json

try:
    from stable_baselines3.common.callbacks import BaseCallback
except Exception:  # pragma: no cover
    BaseCallback = object  # type: ignore


class QuadKpiCallback(BaseCallback):
    """
    Used by train/resume scripts.

    What it does:
    - Periodic checkpointing: model + VecNormalize
    - Periodic deterministic evaluation on a fresh eval env
    - KPI aggregation (success_rate/steps/return/dist_end + crash_reason stats)
    - Append-friendly outputs: eval_kpis_<tag>.jsonl and eval_kpis_<tag>.csv

    NOTE:
    - Flexible signature via **_ignored to avoid breaking older scripts.
    """

    def __init__(
        self,
        run_id: str = "",
        phase: str = "",
        tag: str = "",
        scenario: str = "",
        logs_dir: str = "logs",
        save_every_steps: int = 50_000,
        eval_freq: int | None = None,
        eval_every_steps: int | None = None,  # alias
        n_eval_episodes: int = 5,
        eval_env_kwargs: dict | None = None,
        vecnorm_path: str | None = None,
        seed_start: int = 0,
        horizon_steps: int | None = None,
        best_model_path_no_ext: str | None = None,
        checkpoint_dir: str | None = None,
        progress_bar: bool = False,
        verbose: int = 1,
        **_ignored,
    ):
        super().__init__(verbose=verbose)

        self.run_id = run_id
        self.phase = phase
        self.tag = tag
        self.scenario = scenario

        self.logs_dir = logs_dir
        os.makedirs(self.logs_dir, exist_ok=True)

        self.save_every_steps = int(save_every_steps)

        # Eval freq: prefer explicit eval_freq/eval_every_steps, else follow save_every_steps
        if eval_freq is None and eval_every_steps is not None:
            eval_freq = int(eval_every_steps)
        self.eval_freq = int(eval_freq) if eval_freq is not None else int(self.save_every_steps)

        self.n_eval_episodes = int(n_eval_episodes)
        self.eval_env_kwargs = dict(eval_env_kwargs or {})
        self.vecnorm_path = vecnorm_path
        self.seed_start = int(seed_start)

        if horizon_steps is None:
            horizon_steps = int(self.eval_env_kwargs.get("max_steps", 1000))
        self.horizon_steps = int(horizon_steps)

        if best_model_path_no_ext is None:
            best_model_path_no_ext = os.path.join(self.logs_dir, f"best_{self.tag}_quad")
        self.best_model_path_no_ext = best_model_path_no_ext

        if checkpoint_dir is None:
            checkpoint_dir = os.path.join(self.logs_dir, "checkpoints", self.tag or "default")
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        self.best_success_rate = -1.0
        self.best_steps_mean = -1.0
        self.best_return_mean = -1e18

        self.eval_jsonl_path = os.path.join(self.logs_dir, f"eval_kpis_{self.tag}.jsonl")
        self.eval_csv_path = os.path.join(self.logs_dir, f"eval_kpis_{self.tag}.csv")

        if not os.path.exists(self.eval_csv_path):
            with open(self.eval_csv_path, "w", encoding="utf-8") as f:
                f.write("timesteps,success_rate,steps_mean,return_mean,dist_end_mean,crash_reason_top\n")

        self.progress_bar = bool(progress_bar)

    def _save_vecnorm(self) -> None:
        try:
            env = self.training_env
            if env is not None and hasattr(env, "save") and self.vecnorm_path:
                os.makedirs(os.path.dirname(self.vecnorm_path), exist_ok=True)
                env.save(self.vecnorm_path)
        except Exception:
            pass

    def _checkpoint(self) -> None:
        try:
            ckpt_no_ext = os.path.join(self.checkpoint_dir, f"ckpt_{int(self.num_timesteps)}")
            self.model.save(ckpt_no_ext)
        except Exception as e:
            if self.verbose:
                print(f"[WARN] checkpoint model save failed: {e}")
        self._save_vecnorm()

    def _run_eval_once(self, seed: int) -> dict:
        # IMPORTANT: make_vec_env_quad must exist in quad_env.py already
        env = make_vec_env_quad(
            n_envs=1,
            seed=seed,
            env_kwargs=self.eval_env_kwargs,
            monitor_dir=None,
            use_subproc=False,
            vecnorm_path=self.vecnorm_path,
            training=False,
            scenario=self.scenario,
            phase=self.phase,
        )

        obs = env.reset()
        rnn_state = None
        episode_start = np.ones((1,), dtype=bool)

        ep_ret = 0.0
        steps = 0
        dist_end = float("nan")
        crash_reason = None
        success_flag = False

        for t in range(1, self.horizon_steps + 1):
            action, rnn_state = self.model.predict(
                obs, state=rnn_state, episode_start=episode_start, deterministic=True
            )
            obs, reward, done, infos = env.step(action)
            info0 = infos[0] if isinstance(infos, (list, tuple)) else infos

            ep_ret += float(reward[0]) if isinstance(reward, (list, np.ndarray)) else float(reward)
            steps = t

            done_flag = bool(done[0]) if isinstance(done, (list, np.ndarray)) else bool(done)
            episode_start = np.array([done_flag], dtype=bool)

            if done_flag:
                success_flag = bool(info0.get("is_success", False))
                dist_end = float(info0.get("dist", np.nan))
                crash_reason = info0.get("crash_reason", None)
                break

        try:
            env.close()
        except Exception:
            pass

        return {
            "success": bool(success_flag),
            "steps": int(steps),
            "return": float(ep_ret),
            "dist_end": float(dist_end),
            "crash_reason": crash_reason,
        }

    def _evaluate(self) -> dict:
        recs = []
        crash_reasons = {}

        for i in range(self.n_eval_episodes):
            r = self._run_eval_once(seed=self.seed_start + i)
            recs.append(r)
            if r["crash_reason"] is not None:
                k = str(r["crash_reason"])
                crash_reasons[k] = crash_reasons.get(k, 0) + 1

        success_rate = float(np.mean([r["success"] for r in recs])) if recs else 0.0
        steps_mean = float(np.mean([r["steps"] for r in recs])) if recs else float("nan")
        return_mean = float(np.mean([r["return"] for r in recs])) if recs else float("nan")
        dist_end_mean = float(np.mean([r["dist_end"] for r in recs])) if recs else float("nan")

        crash_top = None
        if crash_reasons:
            crash_top = sorted(crash_reasons.items(), key=lambda x: (-x[1], x[0]))[0][0]

        rec = {
            "timesteps": int(self.num_timesteps),
            "success_rate": success_rate,
            "steps_mean": steps_mean,
            "return_mean": return_mean,
            "dist_end_mean": dist_end_mean,
            "crash_reasons": crash_reasons,
        }

        try:
            with open(self.eval_jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass

        try:
            with open(self.eval_csv_path, "a", encoding="utf-8") as f:
                f.write(f"{rec['timesteps']},{success_rate},{steps_mean},{return_mean},{dist_end_mean},{crash_top}\n")
        except Exception:
            pass

        is_better = (
            (success_rate > self.best_success_rate) or
            (success_rate == self.best_success_rate and steps_mean > self.best_steps_mean) or
            (success_rate == self.best_success_rate and steps_mean == self.best_steps_mean and return_mean > self.best_return_mean)
        )
        if is_better:
            self.best_success_rate = float(success_rate)
            self.best_steps_mean = float(steps_mean)
            self.best_return_mean = float(return_mean)
            try:
                self.model.save(self.best_model_path_no_ext)
                self._save_vecnorm()
            except Exception as e:
                if self.verbose:
                    print(f"[WARN] best model save failed: {e}")

        if self.verbose:
            print(
                f"[Eval][{self.tag}] t={int(self.num_timesteps)} "
                f"succ={success_rate:.2%} steps_mean={steps_mean:.1f} "
                f"ret_mean={return_mean:.2f} dist_end_mean={dist_end_mean:.3f} "
                f"crash_top={crash_top}"
            )
        return rec

    def _on_step(self) -> bool:
        if self.save_every_steps > 0 and (self.num_timesteps % self.save_every_steps == 0):
            self._checkpoint()
        if self.eval_freq > 0 and (self.num_timesteps % self.eval_freq == 0):
            self._evaluate()
        return True