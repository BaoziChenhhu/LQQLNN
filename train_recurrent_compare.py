# train_recurrent_compare.py
# Phase-1 hover: survival-first training loop with:
# - run_id / phase directory management
# - VecNormalize save/load
# - resume
# - optional periodic survival evaluation (success_rate) and best-model saving
#
# NOTE: It does not change your model definition files.
# It only passes explicit policy_kwargs (hidden=128, proj=64) to avoid simplifying architecture.

from __future__ import annotations

import argparse
import inspect
import json
import os
from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np

from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from sb3_contrib import RecurrentPPO

from quad_env import QuadrotorEnv
from recurrent_liquid_policy import RecurrentLstmProjPolicy, RecurrentLiquidPolicy


def _now_run_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _safe_mkdir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _json_dump(obj: Any, path: str) -> None:
    def _default(o):
        if hasattr(o, "tolist"):
            return o.tolist()
        if hasattr(o, "__dict__"):
            return o.__dict__
        return str(o)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_default)


def _filter_kwargs_for_init(cls, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Make the script robust to signature differences across versions.
    If __init__ accepts **kwargs, return all.
    Otherwise keep only explicit parameters.
    """
    try:
        sig = inspect.signature(cls.__init__)
        for p in sig.parameters.values():
            if p.kind == p.VAR_KEYWORD:
                return dict(kwargs)
        allowed = set(sig.parameters.keys())
        allowed.discard("self")
        return {k: v for k, v in kwargs.items() if k in allowed}
    except Exception:
        return dict(kwargs)


def _make_train_env(seed: int, env_kwargs: Dict[str, Any], monitor_path: Optional[str]) -> VecNormalize:
    def _make():
        env = QuadrotorEnv(**env_kwargs)
        if monitor_path is not None:
            env = Monitor(env, filename=monitor_path)
        return env

    venv = make_vec_env(env_id=_make, n_envs=1, seed=seed, vec_env_cls=DummyVecEnv)
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=10.0)
    return venv


def _load_train_env(seed: int, env_kwargs: Dict[str, Any], monitor_path: Optional[str], vecnorm_path: str) -> VecNormalize:
    def _make():
        env = QuadrotorEnv(**env_kwargs)
        if monitor_path is not None:
            env = Monitor(env, filename=monitor_path)
        return env

    base = make_vec_env(env_id=_make, n_envs=1, seed=seed, vec_env_cls=DummyVecEnv)
    venv = VecNormalize.load(vecnorm_path, base)
    venv.training = True
    venv.norm_reward = True
    return venv


def _make_eval_env(seed: int, env_kwargs: Dict[str, Any], vecnorm_path: str) -> VecNormalize:
    def _make():
        return QuadrotorEnv(**env_kwargs)

    base = make_vec_env(env_id=_make, n_envs=1, seed=seed, vec_env_cls=DummyVecEnv)
    venv = VecNormalize.load(vecnorm_path, base)
    venv.training = False
    venv.norm_reward = False
    return venv


class SurvivalEvalCallback(BaseCallback):
    """
    Phase-1 survival eval:
      success = survive to horizon_steps without done=True
    """

    def __init__(
        self,
        eval_env_kwargs: Dict[str, Any],
        vecnorm_path: str,
        eval_freq: int,
        n_eval_episodes: int,
        horizon_steps: int,
        best_model_path_no_ext: str,
        seed_start: int = 0,
        verbose: int = 1,
    ):
        super().__init__(verbose=verbose)
        self.eval_env_kwargs = dict(eval_env_kwargs)
        self.vecnorm_path = vecnorm_path
        self.eval_freq = int(eval_freq)
        self.n_eval_episodes = int(n_eval_episodes)
        self.horizon_steps = int(horizon_steps)
        self.best_model_path_no_ext = best_model_path_no_ext
        self.seed_start = int(seed_start)

        self.best_success_rate = -1.0
        self.best_steps_mean = -1.0
        self.history = []

    def _on_step(self) -> bool:
        if self.eval_freq <= 0:
            return True
        if self.n_calls % self.eval_freq != 0:
            return True

        successes = 0
        steps_list = []
        crash_reasons = {}

        for ep in range(self.n_eval_episodes):
            seed = self.seed_start + ep
            env = _make_eval_env(seed, self.eval_env_kwargs, self.vecnorm_path)
            obs = env.reset()
            rnn_state = None
            episode_start = np.ones((1,), dtype=bool)

            done_any = False
            term_reason = None
            steps = 0

            for t in range(1, self.horizon_steps + 1):
                action, rnn_state = self.model.predict(
                    obs, state=rnn_state, episode_start=episode_start, deterministic=True
                )
                obs, reward, done, infos = env.step(action)
                info0 = infos[0]
                done_flag = bool(done[0]) if isinstance(done, (list, np.ndarray)) else bool(done)
                episode_start = np.array([done_flag], dtype=bool)
                steps = t
                if done_flag:
                    done_any = True
                    term_reason = info0.get("term_reason", None)
                    break

            if (not done_any) and steps >= self.horizon_steps:
                successes += 1
            steps_list.append(steps)
            if term_reason is not None:
                crash_reasons[term_reason] = crash_reasons.get(term_reason, 0) + 1

            try:
                env.close()
            except Exception:
                pass

        success_rate = successes / max(1, self.n_eval_episodes)
        steps_mean = float(np.mean(steps_list)) if steps_list else float("nan")

        rec = {
            "timesteps": int(self.num_timesteps),
            "success_rate": float(success_rate),
            "steps_mean": steps_mean,
            "crash_reasons": crash_reasons,
        }
        self.history.append(rec)

        if self.verbose:
            print(f"[Eval] t={self.num_timesteps} success_rate={success_rate:.2%} steps_mean={steps_mean:.1f} reasons={crash_reasons}")

        is_better = (success_rate > self.best_success_rate) or (success_rate == self.best_success_rate and steps_mean > self.best_steps_mean)
        if is_better:
            self.best_success_rate = float(success_rate)
            self.best_steps_mean = steps_mean
            self.model.save(self.best_model_path_no_ext)
            if self.verbose:
                print(f"[Eval] New best saved: {self.best_model_path_no_ext}.zip")

        return True


def train_one(
    run_dir: str,
    phase: str,
    tag: str,
    policy_cls,
    policy_kwargs: Dict[str, Any],
    env_kwargs: Dict[str, Any],
    total_timesteps: int,
    seed: int,
    device: str,
    resume: bool,
    learning_rate: float,
    n_steps: int,
    batch_size: int,
    n_epochs: int,
    enable_eval: bool,
    eval_freq: int,
    n_eval_episodes: int,
    horizon_steps: int,
):
    phase_dir = os.path.join(run_dir, phase)
    _safe_mkdir(phase_dir)

    monitor_path = os.path.join(phase_dir, f"monitor_{tag}.monitor.csv")
    vecnorm_path = os.path.join(phase_dir, f"vecnormalize_{tag}.pkl")
    model_path_no_ext = os.path.join(phase_dir, f"recurrent_{tag}_quad")
    best_model_path_no_ext = os.path.join(phase_dir, f"best_recurrent_{tag}_quad")

    policy_kwargs = _filter_kwargs_for_init(policy_cls, policy_kwargs)

    if resume and os.path.exists(vecnorm_path) and os.path.exists(model_path_no_ext + ".zip"):
        env = _load_train_env(seed, env_kwargs, monitor_path, vecnorm_path)

        def _infer_policy_kwargs_from_zip(model_path: str) -> dict:
            """
            Infer critical dims from checkpoint params to make resume robust.
            - lstm_hidden_size: inferred from LSTM weight shapes
            - proj_features_dim: inferred from actor_proj weight shape (out_features)
            """
            try:
                from stable_baselines3.common.save_util import load_from_zip_file
            except Exception:
                return {}

            data, params, _pytorch_vars = load_from_zip_file(model_path, device="cpu")
            pk = dict(data.get("policy_kwargs", {}) or {})

            # 1) infer LSTM hidden size if missing
            if "lstm_hidden_size" not in pk:
                for k in ("policy.lstm_actor.weight_hh_l0", "policy.lstm.weight_hh_l0"):
                    if k in params:
                        w = params[k]
                        # weight_hh_l0: (4*hidden, hidden)
                        pk["lstm_hidden_size"] = int(w.shape[1])
                        break
                if "lstm_hidden_size" not in pk:
                    for k in params.keys():
                        if k.endswith("lstm_actor.weight_ih_l0") or k.endswith("lstm.weight_ih_l0"):
                            w = params[k]
                            pk["lstm_hidden_size"] = int(w.shape[0] // 4)
                            break

            # 2) infer proj_features_dim if missing
            if "proj_features_dim" not in pk:
                for k in ("policy.actor_proj.weight",):
                    if k in params:
                        w = params[k]  # (out, in)
                        pk["proj_features_dim"] = int(w.shape[0])
                        break

            return pk

        # --- load with robust policy_kwargs ---
        pk = _infer_policy_kwargs_from_zip(model_path)
        custom_objects = {}
        if pk:
            custom_objects["policy_kwargs"] = pk

        model = RecurrentPPO.load(model_path, env=env, device=device,
                                  custom_objects=custom_objects if custom_objects else None)
        print(f"[Resume] Loaded model: {model_path_no_ext}.zip")
    else:
        env = _make_train_env(seed, env_kwargs, monitor_path)
        model = RecurrentPPO(
            policy=policy_cls,
            env=env,
            policy_kwargs=policy_kwargs,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.0,
            vf_coef=0.5,
            max_grad_norm=0.5,
            tensorboard_log=os.path.join(phase_dir, "tb"),
            seed=seed,
            device=device,
            verbose=1,
        )
        print(f"[Init] New model: {model_path_no_ext}.zip")

    callbacks = []

    ckpt_cb = CheckpointCallback(
        save_freq=max(1, int(n_steps)),
        save_path=os.path.join(phase_dir, "checkpoints"),
        name_prefix=f"ckpt_{tag}",
        save_vecnormalize=True,
    )
    callbacks.append(ckpt_cb)

    if enable_eval:
        eval_env_kwargs = dict(env_kwargs)
        eval_env_kwargs["enable_time_limit"] = False  # horizon-based success
        eval_cb = SurvivalEvalCallback(
            eval_env_kwargs=eval_env_kwargs,
            vecnorm_path=vecnorm_path,
            eval_freq=eval_freq,
            n_eval_episodes=n_eval_episodes,
            horizon_steps=horizon_steps,
            best_model_path_no_ext=best_model_path_no_ext,
            seed_start=seed + 1000,
            verbose=1,
        )
        callbacks.append(eval_cb)

    model.learn(total_timesteps=total_timesteps, callback=CallbackList(callbacks), progress_bar=True)

    model.save(model_path_no_ext)
    env.save(vecnorm_path)
    print(f"[Saved] model={model_path_no_ext}.zip, vecnorm={vecnorm_path}")

    cfg = {
        "run_dir": run_dir,
        "phase": phase,
        "tag": tag,
        "policy_cls": str(policy_cls),
        "policy_kwargs": policy_kwargs,
        "seed": seed,
        "device": device,
        "total_timesteps": total_timesteps,
        "env_kwargs": env_kwargs,
        "hyperparams": {
            "learning_rate": learning_rate,
            "n_steps": n_steps,
            "batch_size": batch_size,
            "n_epochs": n_epochs,
        },
        "eval": {
            "enable_eval": enable_eval,
            "eval_freq": eval_freq,
            "n_eval_episodes": n_eval_episodes,
            "horizon_steps": horizon_steps,
        },
    }
    _json_dump(cfg, os.path.join(phase_dir, f"config_{tag}.json"))

    for c in callbacks:
        if isinstance(c, SurvivalEvalCallback):
            _json_dump(c.history, os.path.join(phase_dir, f"eval_history_{tag}.json"))

    try:
        env.close()
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="phase1_hover", choices=["phase1_hover", "phase2_wind"])
    parser.add_argument("--timesteps", type=int, default=300_000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--algo", default="both", choices=["standard", "liquid", "both"])
    parser.add_argument("--run_id", default=None)
    parser.add_argument("--resume", action="store_true")

    parser.add_argument("--max_steps", type=int, default=1000)
    parser.add_argument("--enable_time_limit", action="store_true")
    parser.add_argument("--random_wind_target", action="store_true")
    parser.add_argument("--wind_target", type=float, nargs=3, default=(0.0, 0.0, 0.0))

    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--n_steps", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--n_epochs", type=int, default=10)

    # Do not simplify: explicit sizes
    parser.add_argument("--lstm_hidden_size", type=int, default=128)
    parser.add_argument("--ltc_hidden_size", type=int, default=128)
    parser.add_argument("--proj_features_dim", type=int, default=64)

    parser.add_argument("--enable_eval", action="store_true")
    parser.add_argument("--eval_freq", type=int, default=50_000)
    parser.add_argument("--n_eval_episodes", type=int, default=10)
    parser.add_argument("--horizon_steps", type=int, default=1000)

    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    models_root = os.path.join(here, "models")
    _safe_mkdir(models_root)

    run_id = args.run_id or _now_run_id()
    run_dir = os.path.join(models_root, run_id)
    _safe_mkdir(run_dir)

    env_kwargs = dict(
        dt=0.02,
        max_steps=int(args.max_steps),
        enable_time_limit=bool(args.enable_time_limit),
        random_wind_target=bool(args.random_wind_target),
        wind_target=tuple(float(x) for x in args.wind_target),
    )
    if args.phase == "phase1_hover":
        env_kwargs["wind_target"] = (0.0, 0.0, 0.0)
        env_kwargs["random_wind_target"] = False

    standard_policy_kwargs = dict(lstm_hidden_size=int(args.lstm_hidden_size), proj_features_dim=int(args.proj_features_dim))
    liquid_policy_kwargs = dict(ltc_hidden_size=int(args.ltc_hidden_size), proj_features_dim=int(args.proj_features_dim))

    if args.algo in ("standard", "both"):
        train_one(
            run_dir, args.phase, "standard",
            RecurrentLstmProjPolicy, standard_policy_kwargs,
            env_kwargs, int(args.timesteps), int(args.seed), args.device, bool(args.resume),
            float(args.learning_rate), int(args.n_steps), int(args.batch_size), int(args.n_epochs),
            bool(args.enable_eval), int(args.eval_freq), int(args.n_eval_episodes), int(args.horizon_steps)
        )

    if args.algo in ("liquid", "both"):
        train_one(
            run_dir, args.phase, "liquid",
            RecurrentLiquidPolicy, liquid_policy_kwargs,
            env_kwargs, int(args.timesteps), int(args.seed) + 1, args.device, bool(args.resume),
            float(args.learning_rate), int(args.n_steps), int(args.batch_size), int(args.n_epochs),
            bool(args.enable_eval), int(args.eval_freq), int(args.n_eval_episodes), int(args.horizon_steps)
        )

    print(f"[Done] run_id={run_id}, run_dir={run_dir}")


if __name__ == "__main__":
    main()