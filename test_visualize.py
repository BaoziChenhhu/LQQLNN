#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
test_visualize.py — Recurrent PPO/LNN policy evaluation (multi-episode, robust, reproducible)

Usage:
python test_visualize.py --run_id 20251218_225547 --phase phase1_hover --scenario hover --algo auto --n_episodes 30 --seed_start 0 --max_steps 1000
"""
from __future__ import annotations

import argparse
import datetime as _dt
import inspect
import json
import os
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Gym warning: keep as-is
try:
    import gym  # noqa
except Exception:
    gym = None  # type: ignore

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from sb3_contrib import RecurrentPPO

# IMPORTANT: import custom policy modules so cloudpickle can resolve classes
try:
    import recurrent_liquid_policy  # noqa: F401
except Exception:
    pass


def _now_compact() -> str:
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def _json_dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _safe_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def _filter_kwargs_for_callable(fn, kwargs: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Keep only kwargs accepted by fn signature (unless it has **kwargs)."""
    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return dict(kwargs), {}
        kept, dropped = {}, {}
        for k, v in kwargs.items():
            if k in params:
                kept[k] = v
            else:
                dropped[k] = v
        return kept, dropped
    except Exception:
        return dict(kwargs), {}


def _sb3_step(env, action):
    """Support both Gym(4-tuple) and Gymnasium(5-tuple) step API."""
    out = env.step(action)
    if isinstance(out, tuple) and len(out) == 5:
        obs, reward, terminated, truncated, info = out
        done = bool(terminated) or bool(truncated)
        return obs, reward, done, bool(terminated), bool(truncated), info
    if isinstance(out, tuple) and len(out) == 4:
        obs, reward, done, info = out
        return obs, reward, bool(done), bool(done), False, info
    raise RuntimeError(f"Unexpected env.step() return: {type(out)}")


def _sb3_reset(env):
    out = env.reset()
    if isinstance(out, tuple) and len(out) == 2:
        obs, info = out
        return obs, info
    return out, {}


def _find_first_existing(candidates: List[Path]) -> Optional[Path]:
    for p in candidates:
        if p.exists():
            return p
    return None


def _glob_fallback(root: Path, pattern: str) -> Optional[Path]:
    hits = sorted(root.rglob(pattern))
    if not hits:
        return None
    hits.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return hits[0]


def _load_json_if_exists(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _peek_model_zip_metadata(model_path: Path) -> Dict[str, Any]:
    """Read minimal metadata from SB3 zip without loading full model (best-effort)."""
    import zipfile
    import pickle

    meta: Dict[str, Any] = {"model_path": str(model_path)}
    try:
        with zipfile.ZipFile(str(model_path), "r") as zf:
            names = set(zf.namelist())
            if "data.pkl" in names:
                raw = zf.read("data.pkl")
                data = pickle.loads(raw)
                for k in ["policy_class", "policy_kwargs", "observation_space", "action_space", "n_envs", "num_timesteps"]:
                    if k in data:
                        meta[k] = str(data[k]) if k in ["policy_class", "observation_space", "action_space"] else data[k]
            if "system_info.txt" in names:
                meta["system_info"] = zf.read("system_info.txt").decode("utf-8", errors="ignore")[:5000]
    except Exception as e:
        meta["peek_error"] = repr(e)
    return meta


def _make_eval_env(env_ctor, env_kwargs: Dict[str, Any], seed: int, vecnorm_path: Optional[Path]) -> Tuple[Any, Dict[str, Any]]:
    env_kwargs = dict(env_kwargs)
    env_kwargs["seed"] = seed

    kept, dropped = _filter_kwargs_for_callable(env_ctor, env_kwargs)

    def _thunk():
        return env_ctor(**kept)

    venv = DummyVecEnv([_thunk])

    vecnorm_loaded = False
    if vecnorm_path is not None and vecnorm_path.exists():
        venv = VecNormalize.load(str(vecnorm_path), venv)
        vecnorm_loaded = True
        venv.training = False
        venv.norm_reward = False

    build = {
        "seed": seed,
        "env_kwargs": env_kwargs,
        "env_kwargs_kept": kept,
        "env_kwargs_dropped": dropped,
        "vecnorm_path": str(vecnorm_path) if vecnorm_path else None,
        "vecnorm_loaded": vecnorm_loaded,
        "obs_space": str(venv.observation_space),
        "act_space": str(venv.action_space),
    }
    return venv, build


def _try_load_model(model_path: Path, algo: str = "auto") -> Tuple[Any, str, Dict[str, Any]]:
    model_meta = _peek_model_zip_metadata(model_path)
    base = str(model_path)
    algo = (algo or "auto").lower()
    is_recurrent_file = ("recurrent" in model_path.name.lower())

    def _attempt(name: str, loader):
        m = loader(base, env=None)
        return m, name

    if algo == "ppo":
        m, nm = _attempt("PPO", PPO.load)
        return m, nm, model_meta
    if algo == "recurrentppo":
        m, nm = _attempt("RecurrentPPO", RecurrentPPO.load)
        return m, nm, model_meta

    order = [("RecurrentPPO", RecurrentPPO.load), ("PPO", PPO.load)] if is_recurrent_file else [("PPO", PPO.load), ("RecurrentPPO", RecurrentPPO.load)]
    errors = []
    for name, loader in order:
        try:
            m, nm = _attempt(name, loader)
            return m, nm, model_meta
        except Exception as e:
            errors.append(f"{name}: {repr(e)}")
    raise RuntimeError(f"auto-load failed: {errors}")


@dataclass
class EpisodeKPI:
    seed: int
    steps: int
    terminated: bool
    truncated: bool
    status_detail: str
    crash_reason: str
    z_rmse: float
    dist_mean: float
    wind_mean_N: float
    wind_max_N: float
    action_smooth_l1: float
    action_mean: float
    action_std: float


def _get_unwrapped_env(venv):
    e = venv
    try:
        if hasattr(e, "venv"):
            e = e.venv
        if hasattr(e, "envs") and e.envs:
            return e.envs[0]
    except Exception:
        pass
    return None


def _get_state_xyz(unwrapped_env) -> Optional[np.ndarray]:
    for attr in ["state", "_state", "x"]:
        if hasattr(unwrapped_env, attr):
            v = np.asarray(getattr(unwrapped_env, attr), dtype=np.float32).reshape(-1)
            if v.size >= 3:
                return v[:3].copy()
    return None


def _get_wind_force(unwrapped_env, info: dict) -> Optional[np.ndarray]:
    for k in ["wind_force", "wind", "wind_vec", "wind_N"]:
        if isinstance(info, dict) and k in info:
            v = np.asarray(info[k], dtype=np.float32).reshape(-1)
            if v.size >= 3:
                return v[:3].copy()
    for attr in ["wind_force", "_wind_force", "wind"]:
        if hasattr(unwrapped_env, attr):
            v = np.asarray(getattr(unwrapped_env, attr), dtype=np.float32).reshape(-1)
            if v.size >= 3:
                return v[:3].copy()
    return None


def _get_crash_reason(info: dict) -> str:
    if not isinstance(info, dict):
        return ""
    for k in ["term_reason", "crash_reason", "termination_reason", "done_reason"]:
        if k in info and info[k] is not None:
            return str(info[k])
    return ""


def _compute_episode_kpis(
    states_xyz: List[np.ndarray],
    wind_norms: List[float],
    actions: List[np.ndarray],
    terminated: bool,
    truncated: bool,
    crash_reason: str,
    seed: int,
    target_xyz: Tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> EpisodeKPI:
    steps = len(states_xyz)
    if steps == 0:
        return EpisodeKPI(seed, 0, terminated, truncated, "EMPTY", crash_reason or "EMPTY",
                          float("nan"), float("nan"), float("nan"), float("nan"), float("nan"),
                          float("nan"), float("nan"))

    xyz = np.vstack(states_xyz)
    tgt = np.array(target_xyz, dtype=np.float32)[None, :]
    err = xyz - tgt

    z_rmse = float(np.sqrt(np.mean(err[:, 2] ** 2)))
    dist = np.sqrt(np.sum(err ** 2, axis=1))
    dist_mean = float(np.mean(dist))

    wind_mean = float(np.mean(wind_norms)) if wind_norms else float("nan")
    wind_max = float(np.max(wind_norms)) if wind_norms else float("nan")

    if len(actions) <= 1:
        smooth = float("nan")
    else:
        a = np.vstack(actions)
        smooth = float(np.mean(np.sum(np.abs(a[1:] - a[:-1]), axis=1)))

    a_all = np.vstack(actions) if actions else np.zeros((0, 1), dtype=np.float32)
    a_mean = float(np.mean(a_all)) if a_all.size else float("nan")
    a_std = float(np.std(a_all)) if a_all.size else float("nan")

    if terminated and not truncated:
        status = "CRASH_TERMINATED"
    elif truncated and not terminated:
        status = "TIME_LIMIT"
    elif terminated and truncated:
        status = "TERMINATED+TRUNCATED"
    else:
        status = "RUNNING_END"

    return EpisodeKPI(seed, steps, terminated, truncated, status, crash_reason or "",
                      z_rmse, dist_mean, wind_mean, wind_max, smooth, a_mean, a_std)


def evaluate_model(
    model_path: Path,
    vecnorm_path: Optional[Path],
    env_ctor,
    base_env_kwargs: Dict[str, Any],
    algo: str,
    n_episodes: int,
    seed_start: int,
    max_steps: int,
    deterministic: bool,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    model, algo_name, model_meta = _try_load_model(model_path, algo=algo)

    buildmeta = {
        "model_path": str(model_path),
        "vecnorm_path": str(vecnorm_path) if vecnorm_path else None,
        "algo_requested": algo,
        "algo_loaded": algo_name,
        "model_meta": model_meta,
        "env_build": None,
        "episodes": [],
        "crash_reason_hist": {},
        "note": "model loaded with env=None; env created per-episode",
    }

    episodes: List[Dict[str, Any]] = []
    crash_hist: Dict[str, int] = {}

    for epi in range(n_episodes):
        seed = seed_start + epi

        env_kwargs = dict(base_env_kwargs)
        env_kwargs["max_steps"] = int(max_steps)
        env_kwargs.setdefault("enable_time_limit", True)

        venv, env_build = _make_eval_env(env_ctor, env_kwargs, seed, vecnorm_path)
        if buildmeta["env_build"] is None:
            buildmeta["env_build"] = env_build

        obs, _ = _sb3_reset(venv)
        unwrapped = _get_unwrapped_env(venv)

        rnn_state = None
        episode_start = np.ones((1,), dtype=bool)

        xyz_hist: List[np.ndarray] = []
        wind_norms: List[float] = []
        act_hist: List[np.ndarray] = []

        terminated = False
        truncated = False
        crash_reason = ""

        for _ in range(max_steps):
            if algo_name == "RecurrentPPO":
                action, rnn_state = model.predict(obs, state=rnn_state, episode_start=episode_start, deterministic=deterministic)
            else:
                action, _ = model.predict(obs, deterministic=deterministic)

            a = np.asarray(action, dtype=np.float32).reshape(-1)
            act_hist.append(a.copy())

            obs, _, done, term, trunc, info = _sb3_step(venv, action)
            episode_start[:] = done

            xyz = _get_state_xyz(unwrapped)
            if xyz is not None:
                xyz_hist.append(xyz)

            w = _get_wind_force(unwrapped, info)
            if w is not None:
                wind_norms.append(float(np.linalg.norm(w)))

            if done:
                terminated = bool(term)
                truncated = bool(trunc)
                crash_reason = _get_crash_reason(info)
                break

        kpi = _compute_episode_kpis(xyz_hist, wind_norms, act_hist, terminated, truncated, crash_reason, seed)
        epi_row = {
            "episode": epi,
            "seed": kpi.seed,
            "steps": kpi.steps,
            "terminated": kpi.terminated,
            "truncated": kpi.truncated,
            "status_detail": kpi.status_detail,
            "crash_reason": kpi.crash_reason,
            "z_rmse": kpi.z_rmse,
            "dist_mean": kpi.dist_mean,
            "wind_mean_N": kpi.wind_mean_N,
            "wind_max_N": kpi.wind_max_N,
            "action_smooth_l1": kpi.action_smooth_l1,
            "action_mean": kpi.action_mean,
            "action_std": kpi.action_std,
        }
        episodes.append(epi_row)

        if kpi.status_detail.startswith("CRASH"):
            key = kpi.crash_reason or "UNKNOWN"
            crash_hist[key] = crash_hist.get(key, 0) + 1

        try:
            venv.close()
        except Exception:
            pass

    steps = np.array([e["steps"] for e in episodes], dtype=np.float32) if episodes else np.array([], dtype=np.float32)
    success = np.array([1.0 if (e["steps"] >= max_steps and (not e["terminated"])) else 0.0 for e in episodes], dtype=np.float32) if episodes else np.array([], dtype=np.float32)
    crashed = np.array([1.0 if (e["terminated"] and (not e["truncated"])) else 0.0 for e in episodes], dtype=np.float32) if episodes else np.array([], dtype=np.float32)

    summary = {
        "algo": algo_name,
        "n_episodes": n_episodes,
        "success_rate": float(np.mean(success)) if success.size else float("nan"),
        "crashed_rate": float(np.mean(crashed)) if crashed.size else float("nan"),
        "mean_steps": float(np.mean(steps)) if steps.size else float("nan"),
        "median_steps": float(np.median(steps)) if steps.size else float("nan"),
        "z_rmse_mean": float(np.nanmean([_safe_float(e["z_rmse"]) for e in episodes])) if episodes else float("nan"),
        "dist_mean_mean": float(np.nanmean([_safe_float(e["dist_mean"]) for e in episodes])) if episodes else float("nan"),
        "wind_mean_mean_N": float(np.nanmean([_safe_float(e["wind_mean_N"]) for e in episodes])) if episodes else float("nan"),
        "wind_max_mean_N": float(np.nanmean([_safe_float(e["wind_max_N"]) for e in episodes])) if episodes else float("nan"),
        "action_smooth_l1_mean": float(np.nanmean([_safe_float(e["action_smooth_l1"]) for e in episodes])) if episodes else float("nan"),
        "action_mean_mean": float(np.nanmean([_safe_float(e["action_mean"]) for e in episodes])) if episodes else float("nan"),
        "action_std_mean": float(np.nanmean([_safe_float(e["action_std"]) for e in episodes])) if episodes else float("nan"),
    }

    buildmeta["episodes"] = episodes
    buildmeta["crash_reason_hist"] = crash_hist
    return summary, {"episodes": episodes}, buildmeta


def _print_table(std: Dict[str, Any], liq: Dict[str, Any]) -> None:
    keys = [
        "algo", "n_episodes", "success_rate", "crashed_rate", "mean_steps", "median_steps",
        "z_rmse_mean", "dist_mean_mean",
        "wind_mean_mean_N", "wind_max_mean_N",
        "action_smooth_l1_mean",
        "action_mean_mean", "action_std_mean",
    ]
    colw = 40
    print("\n" + "=" * 119)
    print(f"{'Metric':<22} | {'Standard':<{colw}} | {'Liquid (Ours)':<{colw}}")
    print("-" * 119)
    for k in keys:
        print(f"{k:<22} | {str(std.get(k,'NA')):<{colw}} | {str(liq.get(k,'NA')):<{colw}}")
    print("=" * 119 + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_id", type=str, required=True)
    ap.add_argument("--phase", type=str, default="phase1_hover")
    ap.add_argument("--scenario", type=str, default="hover")
    ap.add_argument("--algo", type=str, default="auto", choices=["auto", "ppo", "recurrentppo"])
    ap.add_argument("--n_episodes", type=int, default=1)
    ap.add_argument("--seed_start", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=1000)
    ap.add_argument("--deterministic", action="store_true", default=True)
    args = ap.parse_args()

    project_root = Path(os.getcwd())
    run_root = project_root / "models" / args.run_id
    report_id = _now_compact()
    report_dir = run_root / "reports" / report_id
    report_dir.mkdir(parents=True, exist_ok=True)

    std_model = _find_first_existing([run_root / "recurrent_standard_quad.zip"]) or _glob_fallback(run_root, "*standard*quad*.zip")
    liq_model = _find_first_existing([run_root / "recurrent_liquid_quad.zip"]) or _glob_fallback(run_root, "*liquid*quad*.zip")
    if std_model is None or liq_model is None:
        raise FileNotFoundError(f"Cannot locate model zips under {run_root}. standard={std_model}, liquid={liq_model}")

    std_vecnorm = _find_first_existing([run_root / "vecnormalize_standard.pkl", run_root / "vecnormalize.pkl"]) or _glob_fallback(run_root, "*vecnormalize*standard*.pkl") or _glob_fallback(run_root, "*vecnormalize*.pkl")
    liq_vecnorm = _find_first_existing([run_root / "vecnormalize_liquid.pkl", run_root / "vecnormalize.pkl"]) or _glob_fallback(run_root, "*vecnormalize*liquid*.pkl") or _glob_fallback(run_root, "*vecnormalize*.pkl")

    cfg_std = _load_json_if_exists(run_root / "config_standard.json")
    cfg_liq = _load_json_if_exists(run_root / "config_liquid.json")

    from quad_env import QuadrotorEnv  # must match your training env

    def _phase_default_env_kwargs() -> Dict[str, Any]:
        return dict(
            dt=0.02,
            max_steps=int(args.max_steps),
            enable_time_limit=True,
            wind_target=(0.0, 0.0, 0.0),
            wind_noise_std=0.02,
            wind_filter_gain=0.05,
            random_wind_target=False,
        )

    std_env_kwargs = (cfg_std.get("env_kwargs") if isinstance(cfg_std, dict) else None) or _phase_default_env_kwargs()
    liq_env_kwargs = (cfg_liq.get("env_kwargs") if isinstance(cfg_liq, dict) else None) or _phase_default_env_kwargs()

    print(f"\n========== TEST REPORT: run_id={args.run_id}, report_id={report_id}, phase={args.phase}, scenario={args.scenario}, algo={args.algo} ==========\n")

    print(f"[-] Evaluating: {std_model.stem} (phase={args.phase}, tag=standard)")
    try:
        std_summary, std_eps, std_build = evaluate_model(std_model, std_vecnorm, QuadrotorEnv, std_env_kwargs, args.algo, args.n_episodes, args.seed_start, args.max_steps, bool(args.deterministic))
    except Exception as e:
        print(f"    [Error] standard eval failed: {e}")
        std_summary, std_eps, std_build = ({"algo": "FAILED"}, {"episodes": []}, {"error": repr(e), "trace": traceback.format_exc()})

    print("-" * 30)
    print(f"[-] Evaluating: {liq_model.stem} (phase={args.phase}, tag=liquid)")
    try:
        liq_summary, liq_eps, liq_build = evaluate_model(liq_model, liq_vecnorm, QuadrotorEnv, liq_env_kwargs, args.algo, args.n_episodes, args.seed_start, args.max_steps, bool(args.deterministic))
    except Exception as e:
        print(f"    [Error] liquid eval failed: {e}")
        liq_summary, liq_eps, liq_build = ({"algo": "FAILED"}, {"episodes": []}, {"error": repr(e), "trace": traceback.format_exc()})

    _print_table(std_summary, liq_summary)

    _json_dump(report_dir / "summary_standard.json", std_summary)
    _json_dump(report_dir / "summary_liquid.json", liq_summary)
    _json_dump(report_dir / "episodes_standard.json", std_eps)
    _json_dump(report_dir / "episodes_liquid.json", liq_eps)
    _json_dump(report_dir / "buildmeta_standard.json", std_build)
    _json_dump(report_dir / "buildmeta_liquid.json", liq_build)
    _json_dump(report_dir / "summary_all.json", {"standard": std_summary, "liquid": liq_summary})

    if isinstance(std_build, dict) and std_build.get("crash_reason_hist"):
        print("[Crash reasons] standard:", std_build["crash_reason_hist"])
    if isinstance(liq_build, dict) and liq_build.get("crash_reason_hist"):
        print("[Crash reasons] liquid  :", liq_build["crash_reason_hist"])

    print(f"\n[Saved] report_dir = {report_dir}\n")


if __name__ == "__main__":
    main()