# ============================================================
# recurrent_liquid_policy.py
# (Compatibility + Robust resume for RecurrentPPO liquid policy)
# ============================================================

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union, Callable

import numpy as np
import torch as th
import torch.nn as nn
from gymnasium import spaces

from stable_baselines3.common.type_aliases import Schedule
from stable_baselines3.common.torch_layers import MlpExtractor

from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy

# ncps (Liquid Time-Constant / Neural Circuit Policies)
try:
    from ncps.torch import LTC
    from ncps.wirings import AutoNCP
except Exception as e:
    LTC = None
    AutoNCP = None


# -------------------------
# config
# -------------------------
@dataclass
class LiquidConfig:
    units: int = 128
    output_size: int = 64
    sparsity_level: float = 0.5
    seed: int = 0


def _is_hc_tuple(x: Any) -> bool:
    # (h, c) where both are tensors
    return (
        isinstance(x, tuple)
        and len(x) == 2
        and th.is_tensor(x[0])
        and th.is_tensor(x[1])
    )


def _remap_state_dict_keys(sd: Dict[str, th.Tensor]) -> Dict[str, th.Tensor]:
    """
    Remap legacy prefixes:
      - liquid_actor -> ltc_actor
      - liquid_critic -> ltc_critic
      - _actor_proj -> actor_proj
      - _critic_proj -> critic_proj
    """
    out = dict(sd)

    def _rename(old: str, new: str):
        if old in out and new not in out:
            out[new] = out.pop(old)

    # prefix remap
    for k in list(out.keys()):
        if k.startswith("liquid_actor."):
            newk = "ltc_actor." + k[len("liquid_actor."):]
            if newk not in out:
                out[newk] = out[k]
        if k.startswith("liquid_critic."):
            newk = "ltc_critic." + k[len("liquid_critic."):]
            if newk not in out:
                out[newk] = out[k]

    # direct key remap
    for old, new in [
        ("_actor_proj.weight", "actor_proj.weight"),
        ("_actor_proj.bias", "actor_proj.bias"),
        ("_critic_proj.weight", "critic_proj.weight"),
        ("_critic_proj.bias", "critic_proj.bias"),
    ]:
        _rename(old, new)

    return out


class _BaseRecurrentCorePolicy(RecurrentActorCriticPolicy):
    """
    Base class:
      - adds projection heads (actor_proj / critic_proj)
      - provides a compatibility-aware load_state_dict
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        proj_features_dim: int = 64,
        net_arch: Optional[List[int]] = None,
        activation_fn: type[nn.Module] = nn.Tanh,
        ortho_init: bool = True,
        log_std_init: float = 0.0,
        use_sde: bool = False,
        sde_net_arch: Optional[List[int]] = None,
        use_expln: bool = False,
        squash_output: bool = False,
        features_extractor_class: type[nn.Module] = None,
        features_extractor_kwargs: Optional[Dict[str, Any]] = None,
        normalize_images: bool = True,
        optimizer_class: type[th.optim.Optimizer] = th.optim.Adam,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
        lstm_hidden_size: int = 128,
        n_lstm_layers: int = 1,
        shared_lstm: bool = False,
        enable_critic_lstm: bool = True,
        **kwargs,
    ):
        super().__init__(
            observation_space=observation_space,
            action_space=action_space,
            lr_schedule=lr_schedule,
            net_arch=net_arch,
            activation_fn=activation_fn,
            ortho_init=ortho_init,
            log_std_init=log_std_init,
            use_sde=use_sde,
            sde_net_arch=sde_net_arch,
            use_expln=use_expln,
            squash_output=squash_output,
            features_extractor_class=features_extractor_class,
            features_extractor_kwargs=features_extractor_kwargs,
            normalize_images=normalize_images,
            optimizer_class=optimizer_class,
            optimizer_kwargs=optimizer_kwargs,
            lstm_hidden_size=lstm_hidden_size,
            n_lstm_layers=n_lstm_layers,
            shared_lstm=shared_lstm,
            enable_critic_lstm=enable_critic_lstm,
            **kwargs,
        )

        self.proj_features_dim = int(proj_features_dim)
        self.actor_features_dim = int(proj_features_dim)
        self.critic_features_dim = int(proj_features_dim)

        # project LSTM output -> proj_features_dim
        self.actor_proj = nn.Linear(self.lstm_hidden_size, self.actor_features_dim)
        self.critic_proj = nn.Linear(self.lstm_hidden_size, self.critic_features_dim)

        # rebuild MLP extractor to match proj dim
        self.mlp_extractor = MlpExtractor(
            self.actor_features_dim,
            net_arch if net_arch is not None else [64, 64],
            activation_fn,
            device=self.device,
        )

    def load_state_dict(self, state_dict: Dict[str, th.Tensor], strict: bool = True):
        """
        Compatibility-aware state_dict loading.

        1) remap legacy keys
        2) strict load first
        3) if any RuntimeError (shape mismatch included), filter mismatched shapes and retry strict=False
        """
        state_dict = _remap_state_dict_keys(state_dict)

        try:
            return super().load_state_dict(state_dict, strict=strict)
        except RuntimeError as e:
            warnings.warn(
                f"[recurrent_liquid_policy] Strict load failed, retrying with shape-filtered strict=False. Error: {e}",
                RuntimeWarning,
            )

        own_sd = self.state_dict()
        filtered: Dict[str, th.Tensor] = {}
        mismatched = []

        for k, v in state_dict.items():
            if k not in own_sd:
                continue
            try:
                if own_sd[k].shape == v.shape:
                    filtered[k] = v
                else:
                    mismatched.append((k, tuple(v.shape), tuple(own_sd[k].shape)))
            except Exception:
                mismatched.append((k, None, tuple(own_sd[k].shape)))

        if mismatched:
            show = mismatched[:8]
            warnings.warn(
                "[recurrent_liquid_policy] Dropped mismatched keys (showing up to 8): "
                + ", ".join([f"{k}: ckpt{cs} vs cur{ts}" for k, cs, ts in show]),
                RuntimeWarning,
            )

        return super().load_state_dict(filtered, strict=False)


class RecurrentLiquidPolicy(_BaseRecurrentCorePolicy):
    """
    Liquid policy:
      - Uses ncps.torch.LTC modules (ltc_actor / ltc_critic)
      - Uses LSTM states as "carrier" to satisfy RecurrentPPO interface
      - Projects LTC output -> proj_features_dim (actor_proj/critic_proj)
    """

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        lr_schedule: Schedule,
        proj_features_dim: int = 64,
        liquid_cfg: Optional[Union[LiquidConfig, Dict[str, Any]]] = None,
        **kwargs,
    ):
        if LTC is None or AutoNCP is None:
            raise ImportError(
                "ncps is required for RecurrentLiquidPolicy. "
                "Please install ncps: pip install ncps"
            )

        super().__init__(
            observation_space=observation_space,
            action_space=action_space,
            lr_schedule=lr_schedule,
            proj_features_dim=proj_features_dim,
            **kwargs,
        )

        if liquid_cfg is None:
            self.liquid_cfg = LiquidConfig()
        elif isinstance(liquid_cfg, dict):
            self.liquid_cfg = LiquidConfig(**liquid_cfg)
        else:
            self.liquid_cfg = liquid_cfg

        # Build wiring
        wiring = AutoNCP(
            units=int(self.liquid_cfg.units),
            output_size=int(self.liquid_cfg.output_size),
            sparsity_level=float(self.liquid_cfg.sparsity_level),
            seed=int(self.liquid_cfg.seed),
        )

        # LTC actor/critic: input = extracted features dim (flat obs features)
        self.ltc_actor = LTC(self.features_dim, wiring)
        self.ltc_critic = LTC(self.features_dim, wiring)

        # Override projections: LTC output -> proj_features_dim
        self.actor_proj = nn.Linear(int(self.liquid_cfg.output_size), self.actor_features_dim)
        self.critic_proj = nn.Linear(int(self.liquid_cfg.output_size), self.critic_features_dim)

    def _unpack_states(
        self,
        lstm_states: Any,
        batch_size: int,
        seq_len: int,
    ) -> Tuple[Tuple[th.Tensor, th.Tensor], Tuple[th.Tensor, th.Tensor]]:
        """
        Make predict()/predict_values() robust.

        Acceptable inputs:
          - ((h_a, c_a), (h_c, c_c))
          - (h, c) where both tensors -> treated as shared for actor+critic
        """
        # Case 1: (h, c) tensors -> replicate for actor+critic
        if _is_hc_tuple(lstm_states):
            return lstm_states, lstm_states

        # Case 2: ((h_a, c_a), (h_c, c_c))
        if (
            isinstance(lstm_states, tuple)
            and len(lstm_states) == 2
            and _is_hc_tuple(lstm_states[0])
            and _is_hc_tuple(lstm_states[1])
        ):
            return lstm_states[0], lstm_states[1]

        # Fallback: create zeros
        h = th.zeros((self.n_lstm_layers, batch_size, self.lstm_hidden_size), device=self.device)
        c = th.zeros((self.n_lstm_layers, batch_size, self.lstm_hidden_size), device=self.device)
        return (h, c), (h, c)

    def _process_sequence(
        self,
        features: th.Tensor,
        lstm_states: Tuple[Tuple[th.Tensor, th.Tensor], Tuple[th.Tensor, th.Tensor]],
        episode_starts: th.Tensor,
        deterministic: bool,
    ) -> Tuple[th.Tensor, th.Tensor, Tuple[Tuple[th.Tensor, th.Tensor], Tuple[th.Tensor, th.Tensor]]]:
        """
        Replace base LSTM forward with LTC forward.

        We still carry and return LSTM-shaped states to satisfy RecurrentPPO interface,
        but the actual transition is done by LTC.
        """
        n_envs = features.shape[0]
        batch_size = n_envs
        seq_len = 1

        (h_a, c_a), (h_c, c_c) = self._unpack_states(lstm_states, batch_size=batch_size, seq_len=seq_len)

        # LTC step expects [batch, features_dim]
        a_out, _ = self.ltc_actor(features)
        c_out, _ = self.ltc_critic(features)

        # project to mlp input dim
        a_latent_in = self.actor_proj(a_out)
        c_latent_in = self.critic_proj(c_out)

        # keep carrier states unchanged (we just pass through)
        new_states = ((h_a, c_a), (h_c, c_c))
        return a_latent_in, c_latent_in, new_states

    def forward(
        self,
        obs: th.Tensor,
        lstm_states: Tuple[Tuple[th.Tensor, th.Tensor], Tuple[th.Tensor, th.Tensor]],
        episode_starts: th.Tensor,
        deterministic: bool = False,
    ):
        features = self.extract_features(obs)
        latent_pi, latent_vf, new_lstm_states = self._process_sequence(
            features, lstm_states, episode_starts, deterministic
        )

        latent_pi, latent_vf = self.mlp_extractor(latent_pi)

        distribution = self._get_action_dist_from_latent(latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        values = self.value_net(latent_vf)
        return actions, values, log_prob, new_lstm_states

    def get_distribution(
        self,
        obs: th.Tensor,
        lstm_states: Tuple[Tuple[th.Tensor, th.Tensor], Tuple[th.Tensor, th.Tensor]],
        episode_starts: th.Tensor,
    ):
        features = self.extract_features(obs)
        latent_pi, _, _ = self._process_sequence(features, lstm_states, episode_starts, deterministic=False)
        latent_pi, _ = self.mlp_extractor(latent_pi)
        return self._get_action_dist_from_latent(latent_pi)

    def evaluate_actions(
        self,
        obs: th.Tensor,
        actions: th.Tensor,
        lstm_states: Tuple[Tuple[th.Tensor, th.Tensor], Tuple[th.Tensor, th.Tensor]],
        episode_starts: th.Tensor,
    ):
        features = self.extract_features(obs)
        latent_pi, latent_vf, new_lstm_states = self._process_sequence(features, lstm_states, episode_starts, deterministic=False)
        latent_pi, latent_vf = self.mlp_extractor(latent_pi)

        distribution = self._get_action_dist_from_latent(latent_pi)
        log_prob = distribution.log_prob(actions)
        entropy = distribution.entropy()
        values = self.value_net(latent_vf)
        return values, log_prob, entropy, new_lstm_states

    def predict_values(
        self,
        obs: th.Tensor,
        lstm_states: Any,
        episode_starts: th.Tensor,
    ) -> th.Tensor:
        features = self.extract_features(obs)
        batch_size = features.shape[0]
        (h_a, c_a), (h_c, c_c) = self._unpack_states(lstm_states, batch_size=batch_size, seq_len=1)

        v_out, _ = self.ltc_critic(features)
        latent_vf_in = self.critic_proj(v_out)
        _, latent_vf = self.mlp_extractor(latent_vf_in)
        return self.value_net(latent_vf)