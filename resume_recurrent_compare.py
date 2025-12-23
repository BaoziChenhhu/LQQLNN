#（保持你原文件其余部分不变，只给你完整文件更安全：以下为可直接覆盖版）

#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

import torch as th

from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.save_util import load_from_zip_file, save_to_zip_file
from stable_baselines3.common.callbacks import BaseCallback, CallbackList

from sb3_contrib.ppo_recurrent import RecurrentPPO

from quad_env import make_vec_env_quad


# =========================
# JSON helpers
# =========================
def _to_jsonable(x: Any) -> Any:
    if x is None:
        return None
    if isinstance(x, (str, int, float, bool)):
        return x
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, set):
        return sorted([_to_jsonable(v) for v in x])
    if isinstance(x, th.Tensor):
        return {"__tensor__": True, "shape": list(x.shape), "dtype": str(x.dtype), "device": str(x.device)}
    if isinstance(x, type):
        return f"{x.__module__}.{x.__name__}"
    if callable(x):
        return getattr(x, "__name__", str(x))
    return str(x)


def _json_dump(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(obj), f, ensure_ascii=False, indent=2)


# =========================
# fs helpers
# =========================
def _safe_makedirs(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def _backup_file(src: str, dst: str) -> None:
    if src and os.path.isfile(src):
        _safe_makedirs(os.path.dirname(dst))
        shutil.copy2(src, dst)


def _timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S", time.localtime())


# =========================
# callback helpers
# =========================
class PeriodicSaverCallback(BaseCallback):
    """标准 SB3 callback：每隔 N steps 保存一次 model + VecNormalize。"""

    def __init__(self, every_steps: int, model_path: str, vecnorm_path: str, verbose: int = 0):
        super().__init__(verbose=verbose)
        self.every_steps = int(every_steps)
        self.model_path = model_path
        self.vecnorm_path = vecnorm_path
        self._last_saved = 0

    def _on_training_start(self) -> None:
        self._last_saved = int(self.model.num_timesteps)

    def _on_step(self) -> bool:
        if self.every_steps <= 0:
            return True
        cur = int(self.model.num_timesteps)
        if cur - self._last_saved >= self.every_steps:
            self.model.save(self.model_path)
            try:
                env = self.training_env
                if isinstance(env, VecNormalize):
                    env.save(self.vecnorm_path)
            except Exception:
                pass
            self._last_saved = cur
        return True


class CallableWrapperCallback(BaseCallback):
    """把 callable 包装成 BaseCallback，避免塞进 CallbackList 时 init_callback 报错。"""

    def __init__(self, fn, verbose: int = 0):
        super().__init__(verbose=verbose)
        self.fn = fn

    def _on_step(self) -> bool:
        try:
            return bool(self.fn(self.locals, self.globals))
        except TypeError:
            return bool(self.fn())
        except Exception:
            return True


def _try_make_kpi_callback(out_dir: str, tag: str) -> Optional[Any]:
    try:
        from quad_env import QuadKpiCallback  # type: ignore
    except Exception:
        return None

    try:
        sig = inspect.signature(QuadKpiCallback.__init__)
        allowed = set(sig.parameters.keys())
        allowed.discard("self")
        kwargs = {"out_dir": out_dir, "tag": tag}
        kwargs = {k: v for k, v in kwargs.items() if k in allowed}
        return QuadKpiCallback(**kwargs)  # type: ignore
    except Exception:
        return None


# =========================
# zip read + compat patch
# =========================
_PROJ_KEYS = (
    "actor_proj.weight",
    "actor_proj.bias",
    "critic_proj.weight",
    "critic_proj.bias",
)


def _load_zip(model_path: str, device: str) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    try:
        data, params, pytorch_vars = load_from_zip_file(
            model_path, device=device, custom_objects=None, print_system_info=False
        )
    except TypeError:
        data, params, pytorch_vars = load_from_zip_file(model_path, device=device, custom_objects=None)
    data = data if isinstance(data, dict) else {}
    params = params if isinstance(params, dict) else {}
    pytorch_vars = pytorch_vars if isinstance(pytorch_vars, dict) else {}
    return data, params, pytorch_vars


def _infer_feature_dim_from_policy_sd(policy_sd: Dict[str, Any]) -> Optional[int]:
    for k in ("mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight"):
        if k in policy_sd and isinstance(policy_sd[k], th.Tensor) and policy_sd[k].ndim == 2:
            return int(policy_sd[k].shape[1])
    return None


def _infer_liquid_units_and_output_size(policy_sd: Dict[str, th.Tensor]) -> Tuple[Optional[int], Optional[int]]:
    """
    Infer LTC wiring dimensions from checkpoint state_dict.

    In ncps.torch LTC, rnn_cell.output_w length equals wiring output_size.
    rnn_cell.w is square [units, units].
    """
    units: Optional[int] = None
    out_size: Optional[int] = None

    candidates = [
        "ltc_actor.rnn_cell",
        "liquid_actor.rnn_cell",
        "ltc_critic.rnn_cell",
        "liquid_critic.rnn_cell",
    ]
    for base in candidates:
        w_key = f"{base}.w"
        ow_key = f"{base}.output_w"
        if units is None and w_key in policy_sd:
            try:
                units = int(policy_sd[w_key].shape[0])
            except Exception:
                pass
        if out_size is None and ow_key in policy_sd:
            try:
                out_size = int(policy_sd[ow_key].numel())
            except Exception:
                pass
        if units is not None and out_size is not None:
            break

    return units, out_size


def _prepare_policy_kwargs(tag: str, data: Dict[str, Any], policy_sd: Dict[str, th.Tensor]) -> Dict[str, Any]:
    """
    Rebuild policy_kwargs to be compatible with the current python codebase.

    Key point for [liquid]:
      - proj_features_dim is the MLP input dim (after actor/critic projection)
      - liquid_cfg.output_size is the LTC wiring output dim (length of rnn_cell.output_w in checkpoint)
    They are NOT always the same.
    """
    saved_pk: Dict[str, Any] = {}
    if isinstance(data.get("policy_kwargs"), dict):
        saved_pk = dict(data["policy_kwargs"])

    # Infer MLP input dim (proj_features_dim)
    feature_dim = _infer_feature_dim(policy_sd)
    if feature_dim is None:
        for k in ("actor_proj.weight", "_actor_proj.weight", "critic_proj.weight", "_critic_proj.weight"):
            if k in policy_sd:
                try:
                    feature_dim = int(policy_sd[k].shape[0])
                    break
                except Exception:
                    pass
    if feature_dim is None:
        feature_dim = 64

    if tag == "liquid":
        saved_cfg = saved_pk.get("liquid_cfg")
        if not isinstance(saved_cfg, dict):
            saved_cfg = {}

        units_sd, out_sd = _infer_liquid_units_and_output_size(policy_sd)

        # Units: prefer saved -> checkpoint -> heuristic
        units = None
        try:
            if "units" in saved_cfg:
                units = int(saved_cfg["units"])
        except Exception:
            units = None
        if units is None:
            units = units_sd
        if units is None:
            units = max(32, int(feature_dim) * 2)

        # Output size: MUST match checkpoint if present
        out_size = None
        try:
            if "output_size" in saved_cfg:
                out_size = int(saved_cfg["output_size"])
        except Exception:
            out_size = None
        if out_sd is not None:
            out_size = out_sd
        if out_size is None:
            out_size = min(int(feature_dim), max(4, int(units) - 3))

        sparsity_level = saved_cfg.get("sparsity_level", 0.5)
        seed = saved_cfg.get("seed", 0)

        pk = dict(saved_pk)
        pk["proj_features_dim"] = int(feature_dim)
        pk["liquid_cfg"] = {
            "units": int(units),
            "output_size": int(out_size),
            "sparsity_level": float(sparsity_level),
            "seed": int(seed),
        }

        pk.setdefault("lstm_hidden_size", 128)
        pk.setdefault("n_lstm_layers", 1)
        pk.setdefault("shared_lstm", False)
        pk.setdefault("enable_critic_lstm", True)

        print(f"[resume] inferred liquid proj_features_dim={pk['proj_features_dim']}, "
              f"liquid_cfg.units={pk['liquid_cfg']['units']}, liquid_cfg.output_size={pk['liquid_cfg']['output_size']}")

        return pk

    # Standard recurrent policy
    pk = dict(saved_pk)
    pk["proj_features_dim"] = int(feature_dim)
    pk.setdefault("lstm_hidden_size", 128)
    pk.setdefault("n_lstm_layers", 1)
    pk.setdefault("shared_lstm", False)
    pk.setdefault("enable_critic_lstm", True)
    return pk


def _policy_tensor_key_count(policy_sd: Dict[str, Any]) -> int:
    # 近似参数数量：state_dict 中 Tensor 项数（你当前 liquid checkpoint 下为 59）
    n = 0
    for v in policy_sd.values():
        if isinstance(v, th.Tensor):
            n += 1
    return n


def _adam_state_dict_group_template(lr: float) -> Dict[str, Any]:
    """
    从“真实 Adam 的 state_dict”里取 param_group 模板，自动包含 betas/eps/foreach/capturable 等字段，
    以适配不同 torch 版本；随后我们只替换 params。
    """
    p = th.nn.Parameter(th.zeros(1))
    opt = th.optim.Adam([p], lr=float(lr))
    group = opt.state_dict()["param_groups"][0]
    # group["params"] 当前是 [0]，我们之后会替换
    return dict(group)


def _reset_optimizer_state_dict(params: Dict[str, Any], policy_sd: Dict[str, Any], lr_hint: float = 3e-4) -> Dict[str, Any]:
    """
    关键修复：
    - 不能只写 params，否则训练时 Adam.step 会 KeyError: 'betas'
    - 用 Adam 模板 group（含 betas 等字段），只替换 params 列表，state 置空
    """
    n_params = _policy_tensor_key_count(policy_sd)
    if n_params <= 0:
        # 最差兜底：给空
        optim_sd = {"state": {}, "param_groups": [{"params": []}]}
        params["policy.optimizer"] = optim_sd
        return {"n_params": 0, "lr_hint": lr_hint, "template": "empty"}

    group = _adam_state_dict_group_template(lr=float(lr_hint))
    group["params"] = list(range(n_params))
    optim_sd = {"state": {}, "param_groups": [group]}

    params["policy.optimizer"] = optim_sd
    return {"n_params": n_params, "lr_hint": lr_hint, "template": "adam_state_dict_group"}


def _write_patched_zip(
    original_model_path: str,
    out_dir: str,
    data: Dict[str, Any],
    params: Dict[str, Any],
    pytorch_vars: Dict[str, Any],
    suffix: str,
) -> str:
    _safe_makedirs(out_dir)
    base = os.path.basename(original_model_path).replace(".zip", "")
    patched_name = f"patched_{base}_{suffix}_{_timestamp()}.zip"
    patched_path = os.path.join(out_dir, patched_name)

    try:
        save_to_zip_file(patched_path, data=data, params=params, pytorch_variables=pytorch_vars)
    except TypeError:
        save_to_zip_file(patched_path, data, params, pytorch_vars)

    return patched_path


def _prepare_checkpoint_for_load(
    tag: str,
    model_path: str,
    out_dir: str,
    device: str,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    data, params, pytorch_vars = _load_zip(model_path, device=device)

    policy_sd = params.get("policy", None)
    policy_sd = policy_sd if isinstance(policy_sd, dict) else {}

    feature_dim = _infer_feature_dim_from_policy_sd(policy_sd)
    policy_kwargs, pk_meta = _prepare_policy_kwargs(tag, data, feature_dim)

    prep_meta: Dict[str, Any] = {
        "feature_dim": feature_dim,
        "policy_kwargs_meta": pk_meta,
        "patched_proj": False,
        "patched_proj_meta": None,
        "optimizer_reset": False,
        "optimizer_reset_meta": None,
        "patched_path": None,
    }

    patched_needed = False
    suffix_parts: List[str] = []

    if isinstance(feature_dim, int) and feature_dim > 0:
        missing = [k for k in _PROJ_KEYS if k not in policy_sd]
        if missing:
            patched_needed = True
            prep_meta["patched_proj"] = True
            prep_meta["patched_proj_meta"] = {"missing_keys": missing, "feature_dim": feature_dim}

            sample_t = None
            for v in policy_sd.values():
                if isinstance(v, th.Tensor):
                    sample_t = v
                    break
            dtype = sample_t.dtype if sample_t is not None else th.float32
            dev = sample_t.device if sample_t is not None else th.device("cpu")

            W = th.eye(feature_dim, dtype=dtype, device=dev)
            b = th.zeros((feature_dim,), dtype=dtype, device=dev)

            if "actor_proj.weight" in missing:
                policy_sd["actor_proj.weight"] = W.clone()
            if "actor_proj.bias" in missing:
                policy_sd["actor_proj.bias"] = b.clone()
            if "critic_proj.weight" in missing:
                policy_sd["critic_proj.weight"] = W.clone()
            if "critic_proj.bias" in missing:
                policy_sd["critic_proj.bias"] = b.clone()

            params["policy"] = policy_sd
            suffix_parts.append("projfix")

            # lr_hint：优先从 data 取（若无则用 3e-4）
            lr_hint = float(data.get("learning_rate", 3e-4)) if isinstance(data, dict) else 3e-4
            opt_meta = _reset_optimizer_state_dict(params, policy_sd, lr_hint=lr_hint)
            prep_meta["optimizer_reset"] = True
            prep_meta["optimizer_reset_meta"] = opt_meta
            suffix_parts.append("optreset")

    load_path = model_path
    if patched_needed:
        suffix = "_".join(suffix_parts) if suffix_parts else "patched"
        load_path = _write_patched_zip(model_path, out_dir, data, params, pytorch_vars, suffix=suffix)
        prep_meta["patched_path"] = load_path

    custom_objects = {"policy_kwargs": policy_kwargs}
    return load_path, custom_objects, prep_meta


# =========================
# model path helpers
# =========================
def _model_paths(base_dir: str, tag: str) -> Dict[str, str]:
    models_dir = os.path.join(base_dir, "models")
    return {
        "model_path": os.path.join(models_dir, f"recurrent_{tag}_quad.zip"),
        "vecnorm_path": os.path.join(models_dir, f"vec_normalize_{tag}.pkl"),
    }


def _ensure_optimizer_has_betas(model: RecurrentPPO) -> None:
    """
    兜底：如果由于任何原因 optimizer.param_groups 缺 betas，则重建 optimizer。
    """
    try:
        opt = model.policy.optimizer
        if len(opt.param_groups) == 0 or ("betas" not in opt.param_groups[0]):
            lr = float(opt.param_groups[0].get("lr", 3e-4)) if len(opt.param_groups) else 3e-4
            model.policy.optimizer = th.optim.Adam(model.policy.parameters(), lr=lr)
    except Exception:
        model.policy.optimizer = th.optim.Adam(model.policy.parameters(), lr=3e-4)


# =========================
# resume one tag
# =========================
def _resume_one(
    tag: str,
    run_id: str,
    phase: str,
    scenario: str,
    base_dir: str,
    device: str,
    seed: int,
    n_envs: int,
    extra_timesteps: int,
    save_every_steps: int,
    override_lr: Optional[float],
    progress_bar: bool,
    env_kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    ts = _timestamp()
    paths = _model_paths(base_dir, tag)
    model_path = paths["model_path"]
    vecnorm_path = paths["vecnorm_path"]

    resume_logs = os.path.join(base_dir, "resume_logs")
    _safe_makedirs(resume_logs)

    result: Dict[str, Any] = {
        "tag": tag,
        "ok": False,
        "run_id": run_id,
        "phase": phase,
        "scenario": scenario,
        "timestamp": ts,
        "model_path": model_path,
        "vecnorm_path": vecnorm_path,
        "device": device,
        "seed": seed,
        "n_envs": n_envs,
        "extra_steps": extra_timesteps,
        "save_every_steps": save_every_steps,
        "override_lr": override_lr,
        "env_kwargs": env_kwargs,
        "prep_meta": None,
        "backup_path": None,
        "vecnorm_backup_path": None,
        "traceback_path": None,
        "error": None,
        "num_timesteps_before": None,
        "num_timesteps_after": None,
    }

    if not os.path.isfile(model_path):
        result["error"] = f"model not found: {model_path}"
        return result

    backups_dir = os.path.join(base_dir, "backups", tag)
    _safe_makedirs(backups_dir)
    result["backup_path"] = os.path.join(backups_dir, f"{os.path.basename(model_path)}.{ts}.bak")
    _backup_file(model_path, result["backup_path"])

    if os.path.isfile(vecnorm_path):
        result["vecnorm_backup_path"] = os.path.join(backups_dir, f"{os.path.basename(vecnorm_path)}.{ts}.bak")
        _backup_file(vecnorm_path, result["vecnorm_backup_path"])

    set_random_seed(seed)

    env = make_vec_env_quad(
        n_envs=n_envs,
        seed=seed,
        env_kwargs=env_kwargs,
        monitor_dir=os.path.join(base_dir, "monitors", tag),
        training=True,
        scenario=scenario,
        phase=phase,
        vecnorm_path=vecnorm_path,
    )

    try:
        load_path, custom_objects, prep_meta = _prepare_checkpoint_for_load(
            tag=tag, model_path=model_path, out_dir=resume_logs, device=device
        )
        result["prep_meta"] = prep_meta

        model = RecurrentPPO.load(load_path, env=env, device=device, custom_objects=custom_objects)

        # 兜底：若 optimizer group 缺 betas，重建
        _ensure_optimizer_has_betas(model)

        if override_lr is not None:
            for pg in model.policy.optimizer.param_groups:
                pg["lr"] = float(override_lr)

    except Exception as e:
        tb = traceback.format_exc()
        tb_path = os.path.join(resume_logs, f"traceback_{tag}_{ts}.txt")
        with open(tb_path, "w", encoding="utf-8") as f:
            f.write(tb)
        result["traceback_path"] = tb_path
        result["error"] = f"Load failed: {type(e).__name__}: {e}"
        return result

    result["num_timesteps_before"] = int(getattr(model, "num_timesteps", 0))

    # callbacks (全部保证是 BaseCallback)
    callbacks: List[BaseCallback] = []

    kpi_cb = _try_make_kpi_callback(base_dir, tag)
    if isinstance(kpi_cb, BaseCallback):
        callbacks.append(kpi_cb)
    elif callable(kpi_cb):
        callbacks.append(CallableWrapperCallback(kpi_cb))

    if save_every_steps and save_every_steps > 0:
        callbacks.append(PeriodicSaverCallback(save_every_steps, model_path, vecnorm_path))

    callback = None
    if len(callbacks) == 1:
        callback = callbacks[0]
    elif len(callbacks) >= 2:
        callback = CallbackList(callbacks)

    try:
        model.learn(
            total_timesteps=extra_timesteps,
            reset_num_timesteps=False,
            progress_bar=bool(progress_bar),
            callback=callback,
        )

        model.save(model_path)
        if isinstance(env, VecNormalize):
            env.save(vecnorm_path)

        result["num_timesteps_after"] = int(getattr(model, "num_timesteps", 0))
        result["ok"] = True
        return result

    except Exception as e:
        tb = traceback.format_exc()
        tb_path = os.path.join(resume_logs, f"traceback_{tag}_{ts}.txt")
        with open(tb_path, "w", encoding="utf-8") as f:
            f.write(tb)
        result["traceback_path"] = tb_path
        result["error"] = f"Learn failed: {type(e).__name__}: {e}"
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_id", type=str, required=True)
    parser.add_argument("--phase", type=str, required=True)
    parser.add_argument("--scenario", type=str, default="hover")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--n_envs", type=int, default=1)
    parser.add_argument("--extra_timesteps", type=int, default=20000)
    parser.add_argument("--save_every_steps", type=int, default=50000)
    parser.add_argument("--override_lr", type=float, default=None)
    parser.add_argument("--progress_bar", action="store_true")
    parser.add_argument("--tags", type=str, default="standard,liquid")
    args = parser.parse_args()

    base_dir = os.path.join("models", args.run_id, args.phase)
    _safe_makedirs(base_dir)
    _safe_makedirs(os.path.join(base_dir, "models"))

    # IMPORTANT: 不要在 env_kwargs 里传 seed；seed 由 make_vec_env_quad(seed=...) 管理
    env_kwargs: Dict[str, Any] = {}

    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    results: List[Dict[str, Any]] = []

    print("========== RESUME CONFIG ==========")
    print(f"run_id       = {args.run_id}")
    print(f"phase        = {args.phase}")
    print(f"scenario     = {args.scenario}")
    print(f"device       = {args.device}")
    print(f"seed         = {args.seed}")
    print(f"n_envs       = {args.n_envs}")
    print(f"extra_steps  = {args.extra_timesteps}")
    print(f"save_every   = {args.save_every_steps}")
    print(f"override_lr  = {args.override_lr}")
    print(f"progress_bar = {args.progress_bar}")
    print(f"tags         = {','.join(tags)}")
    print("===================================")

    for tag in tags:
        print(f"\n--- Resuming [{tag}] ---")
        r = _resume_one(
            tag=tag,
            run_id=args.run_id,
            phase=args.phase,
            scenario=args.scenario,
            base_dir=base_dir,
            device=args.device,
            seed=args.seed,
            n_envs=args.n_envs,
            extra_timesteps=args.extra_timesteps,
            save_every_steps=args.save_every_steps,
            override_lr=args.override_lr,
            progress_bar=args.progress_bar,
            env_kwargs=env_kwargs,
        )
        results.append(r)
        print(f"[{tag}] ok={r.get('ok')} err={r.get('error')}")

        per_tag_path = os.path.join(base_dir, f"resume_{tag}_{r.get('timestamp','')}.json")
        _json_dump(r, per_tag_path)

    summary_path = os.path.join(base_dir, "resume_summary.json")
    _json_dump(results, summary_path)
    print(f"\nSaved summary -> {summary_path}")


if __name__ == "__main__":
    main()
