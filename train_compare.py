# 环节PG11
import os
import json
import argparse
import datetime
from typing import Any, Dict, Optional

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor

from quad_env import QuadrotorEnv
from liquid_policy import LiquidFeaturesExtractor


# ----------------------------
# Utilities
# ----------------------------
def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _json_default(o: Any):
    """Robust JSON serializer for configs (handles numpy/type/callable)."""
    import numpy as _np

    if isinstance(o, (_np.integer,)):
        return int(o)
    if isinstance(o, (_np.floating,)):
        return float(o)
    if isinstance(o, (_np.ndarray,)):
        return o.tolist()
    if isinstance(o, (set,)):
        return list(o)
    if isinstance(o, (type,)):
        return f"<type:{o.__module__}.{o.__name__}>"
    if callable(o):
        return f"<callable:{getattr(o, '__name__', str(o))}>"
    return str(o)


def _save_json(path: str, obj: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)


# ----------------------------
# Callbacks
# ----------------------------
class WindInjectorCallback(BaseCallback):
    """
    Curriculum wind injection:
    - After warmup_steps: inject wind_target every interval_steps
    - Magnitude grows in two stages
    """
    def __init__(self, warmup_steps: int = 50000, interval_steps: int = 20000, verbose: int = 0):
        super().__init__(verbose)
        self.warmup_steps = int(warmup_steps)
        self.interval_steps = int(interval_steps)

    def _on_step(self) -> bool:
        env = self.training_env.venv.envs[0].unwrapped
        t = self.num_timesteps

        if t > self.warmup_steps and (t % self.interval_steps == 0):
            mag = 1.0 if t < 150000 else 2.0

            rng = getattr(env, "np_random", None)
            if rng is None:
                wind_target = np.random.uniform(-mag, mag, 3)
            else:
                wind_target = rng.uniform(-mag, mag, 3)

            env.set_wind_target(wind_target)

            if self.verbose:
                print(f"[Wind] t={t}: set wind_target={wind_target}")
        return True


class NoOpCallback(BaseCallback):
    """Explicit no-op callback (for Phase-1 hover-only)."""
    def _on_step(self) -> bool:
        return True


# ----------------------------
# Env builder
# ----------------------------
def make_base_venv(log_dir: str, tag: str, seed: int, env_kwargs: Dict[str, Any]) -> DummyVecEnv:
    """QuadrotorEnv -> Monitor -> DummyVecEnv (without VecNormalize)."""
    _ensure_dir(log_dir)
    monitor_path = os.path.join(log_dir, f"monitor_{tag}")

    def _make():
        env = QuadrotorEnv(**env_kwargs)
        env = Monitor(env, filename=monitor_path)
        return env

    venv = DummyVecEnv([_make])
    try:
        venv.seed(seed)
    except Exception:
        pass
    return venv


def make_vec_env(log_dir: str, tag: str, seed: int, env_kwargs: Dict[str, Any]) -> VecNormalize:
    """QuadrotorEnv -> Monitor -> DummyVecEnv -> VecNormalize."""
    venv = make_base_venv(log_dir=log_dir, tag=tag, seed=seed, env_kwargs=env_kwargs)
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)
    return venv


def load_vec_env(vec_path: str, log_dir: str, tag: str, seed: int, env_kwargs: Dict[str, Any]) -> VecNormalize:
    """
    Load VecNormalize stats from vec_path and attach to a new base env (for new log files).
    """
    base_venv = make_base_venv(log_dir=log_dir, tag=tag, seed=seed, env_kwargs=env_kwargs)
    venv = VecNormalize.load(vec_path, base_venv)
    venv.training = True
    venv.norm_reward = True
    return venv


# ----------------------------
# Training core
# ----------------------------
def build_policy_kwargs(use_liquid: bool) -> Optional[Dict[str, Any]]:
    if not use_liquid:
        return None
    return dict(
        features_extractor_class=LiquidFeaturesExtractor,
        features_extractor_kwargs=dict(features_dim=64),
        net_arch=dict(pi=[64, 64], vf=[64, 64]),
    )


def build_ppo_kwargs(seed: int, ppo_kwargs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    base = dict(
        learning_rate=3e-4,
        ent_coef=0.01,
        n_steps=2048,
        batch_size=64,
        seed=seed,
        verbose=1,
        device="auto",
    )
    if ppo_kwargs:
        base.update(ppo_kwargs)
    return base


def train_from_scratch(
    *,
    tag: str,
    use_liquid: bool,
    timesteps: int,
    seed: int,
    log_dir: str,
    out_dir: str,
    env_kwargs: Dict[str, Any],
    enable_wind_curriculum: bool,
    ppo_kwargs: Optional[Dict[str, Any]] = None,
) -> None:
    _ensure_dir(out_dir)
    _ensure_dir(log_dir)

    env = make_vec_env(log_dir=log_dir, tag=tag, seed=seed, env_kwargs=env_kwargs)
    policy_kwargs = build_policy_kwargs(use_liquid)
    ppo_args = build_ppo_kwargs(seed=seed, ppo_kwargs=ppo_kwargs)

    model = PPO("MlpPolicy", env, policy_kwargs=policy_kwargs, **ppo_args)
    callback = WindInjectorCallback(verbose=1) if enable_wind_curriculum else NoOpCallback()

    print(f"\n=== Train-Scratch [{tag}] liquid={use_liquid} timesteps={timesteps}, wind_curriculum={enable_wind_curriculum} ===")
    model.learn(total_timesteps=timesteps, callback=callback)

    model_path = os.path.join(out_dir, f"ppo_{tag}_quad")
    vec_path = os.path.join(out_dir, f"vec_normalize_{tag}.pkl")
    model.save(model_path)
    env.save(vec_path)

    cfg = dict(
        mode="train_from_scratch",
        tag=tag,
        use_liquid=bool(use_liquid),
        timesteps=int(timesteps),
        seed=int(seed),
        enable_wind_curriculum=bool(enable_wind_curriculum),
        env_kwargs=env_kwargs,
        ppo_kwargs=ppo_args,
        policy_kwargs=policy_kwargs,
        outputs=dict(model=model_path + ".zip", vecnormalize=vec_path),
    )
    _save_json(os.path.join(out_dir, f"config_{tag}.json"), cfg)

    try:
        env.close()
    except Exception:
        pass


def continue_from_phase1(
    *,
    tag: str,
    use_liquid: bool,
    timesteps: int,
    seed: int,
    phase1_models_dir: str,
    phase2_log_dir: str,
    phase2_out_dir: str,
    env_kwargs: Dict[str, Any],
    ppo_kwargs: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Phase-2: Continue training from phase-1 hover models, then enable wind curriculum.
    """
    _ensure_dir(phase2_out_dir)
    _ensure_dir(phase2_log_dir)

    phase1_model_path = os.path.join(phase1_models_dir, f"ppo_{tag}_quad")
    phase1_vec_path = os.path.join(phase1_models_dir, f"vec_normalize_{tag}.pkl")
    if (not os.path.exists(phase1_model_path + ".zip")) or (not os.path.exists(phase1_vec_path)):
        raise FileNotFoundError(f"Missing Phase-1 artifacts for tag={tag}: {phase1_model_path}.zip / {phase1_vec_path}")

    env = load_vec_env(vec_path=phase1_vec_path, log_dir=phase2_log_dir, tag=tag, seed=seed, env_kwargs=env_kwargs)

    ppo_args = build_ppo_kwargs(seed=seed, ppo_kwargs=ppo_kwargs)
    model = PPO.load(phase1_model_path, env=env, device=ppo_args.get("device", "auto"))
    callback = WindInjectorCallback(verbose=1)

    print(f"\n=== Train-Continue [{tag}] liquid={use_liquid} timesteps={timesteps}, from Phase-1 -> wind curriculum ON ===")
    model.learn(total_timesteps=timesteps, callback=callback)

    model_path = os.path.join(phase2_out_dir, f"ppo_{tag}_quad")
    vec_path = os.path.join(phase2_out_dir, f"vec_normalize_{tag}.pkl")
    model.save(model_path)
    env.save(vec_path)

    cfg = dict(
        mode="continue_from_phase1",
        tag=tag,
        use_liquid=bool(use_liquid),
        timesteps=int(timesteps),
        seed=int(seed),
        env_kwargs=env_kwargs,
        ppo_kwargs=ppo_args,
        inputs=dict(model=phase1_model_path + ".zip", vecnormalize=phase1_vec_path),
        outputs=dict(model=model_path + ".zip", vecnormalize=vec_path),
        enable_wind_curriculum=True,
    )
    _save_json(os.path.join(phase2_out_dir, f"config_{tag}.json"), cfg)

    try:
        env.close()
    except Exception:
        pass


# ----------------------------
# Main
# ----------------------------
def main():
    parser = argparse.ArgumentParser(description="Train Standard PPO vs Liquid PPO on QuadrotorEnv (Phase-1 hover; Phase-2 wind).")
    parser.add_argument("--phase", type=str, default="hover", choices=["hover", "wind", "both"],
                        help="hover: Phase-1 no-wind; wind: Phase-2 continue from Phase-1 with wind; both: run sequentially.")
    parser.add_argument("--timesteps", type=int, default=300000, help="Timesteps for EACH phase (per agent).")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--run_id", type=str, default=None, help="Optional run id. Default: timestamp.")
    args = parser.parse_args()

    run_id = args.run_id or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = os.path.dirname(os.path.abspath(__file__))

    models_root = os.path.join(base_dir, "models", run_id)
    logs_root = os.path.join(base_dir, "logs", run_id)
    _ensure_dir(models_root)
    _ensure_dir(logs_root)

    _save_json(os.path.join(models_root, "run_meta.json"), dict(
        run_id=run_id,
        created_at=datetime.datetime.now().isoformat(timespec="seconds"),
        phase=args.phase,
        timesteps=int(args.timesteps),
        seed=int(args.seed),
        goal="Phase-1 hover-only (no wind curriculum). Phase-2 continue from Phase-1, then wind curriculum ON.",
    ))

    # 禁用 env 内部随机 wind_target；保留“微弱噪声”
    env_kwargs = dict(
        random_wind_target=False,
        wind_noise_std=0.02,
        wind_filter_gain=0.05,
    )

    # --- Phase-1 paths ---
    phase1_name = "phase1_hover"
    phase1_models_dir = os.path.join(models_root, phase1_name, "models")
    phase1_logs_dir = os.path.join(logs_root, phase1_name)
    _ensure_dir(phase1_models_dir)
    _ensure_dir(phase1_logs_dir)

    # --- Phase-2 paths ---
    phase2_name = "phase2_wind"
    phase2_models_dir = os.path.join(models_root, phase2_name, "models")
    phase2_logs_dir = os.path.join(logs_root, phase2_name)
    _ensure_dir(phase2_models_dir)
    _ensure_dir(phase2_logs_dir)

    if args.phase in ("hover", "both"):
        train_from_scratch(
            tag="standard",
            use_liquid=False,
            timesteps=args.timesteps,
            seed=args.seed,
            log_dir=phase1_logs_dir,
            out_dir=phase1_models_dir,
            env_kwargs=env_kwargs,
            enable_wind_curriculum=False,
        )
        train_from_scratch(
            tag="liquid",
            use_liquid=True,
            timesteps=args.timesteps,
            seed=args.seed,
            log_dir=phase1_logs_dir,
            out_dir=phase1_models_dir,
            env_kwargs=env_kwargs,
            enable_wind_curriculum=False,
        )

    if args.phase in ("wind", "both"):
        try:
            continue_from_phase1(
                tag="standard",
                use_liquid=False,
                timesteps=args.timesteps,
                seed=args.seed,
                phase1_models_dir=phase1_models_dir,
                phase2_log_dir=phase2_logs_dir,
                phase2_out_dir=phase2_models_dir,
                env_kwargs=env_kwargs,
            )
            continue_from_phase1(
                tag="liquid",
                use_liquid=True,
                timesteps=args.timesteps,
                seed=args.seed,
                phase1_models_dir=phase1_models_dir,
                phase2_log_dir=phase2_logs_dir,
                phase2_out_dir=phase2_models_dir,
                env_kwargs=env_kwargs,
            )
        except FileNotFoundError as e:
            print(f"[Warn] {e}")
            print("[Warn] Phase-1 artifacts not found. Falling back to training from scratch with wind curriculum ON.")
            train_from_scratch(
                tag="standard",
                use_liquid=False,
                timesteps=args.timesteps,
                seed=args.seed,
                log_dir=phase2_logs_dir,
                out_dir=phase2_models_dir,
                env_kwargs=env_kwargs,
                enable_wind_curriculum=True,
            )
            train_from_scratch(
                tag="liquid",
                use_liquid=True,
                timesteps=args.timesteps,
                seed=args.seed,
                log_dir=phase2_logs_dir,
                out_dir=phase2_models_dir,
                env_kwargs=env_kwargs,
                enable_wind_curriculum=True,
            )

    print(f"\n[Done] run_id={run_id}")
    print(f"Next (hover eval): python test_visualize.py --run_id {run_id} --phase phase1_hover --scenario hover")
    print(f"Next (wind eval):  python test_visualize.py --run_id {run_id} --phase phase2_wind  --scenario fault")


if __name__ == "__main__":
    main()