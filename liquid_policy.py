import torch
import torch.nn as nn
import gymnasium as gym
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from ncps.torch import LTC
from ncps.wirings import AutoNCP


class LiquidFeaturesExtractor(BaseFeaturesExtractor):
    """
    [ICGNC 2026] Robust Liquid Policy
    改进：
    1. 增加 LayerNorm 稳定输入
    2. 增加神经元数量 (128 units) 提升容量
    """

    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 64):
        # features_dim 增加到 64，传递更多信息给 MLP
        super(LiquidFeaturesExtractor, self).__init__(observation_space, features_dim)

        input_size = observation_space.shape[0]  # 19

        # [Improvement] 增加 LayerNorm
        self.input_norm = nn.LayerNorm(input_size)

        # [Improvement] 增大网络规模
        ncp_total_units = 128
        wiring = AutoNCP(units=ncp_total_units, output_size=features_dim)

        self.ltc_layer = LTC(input_size, wiring, batch_first=True)
        self.linear = nn.Linear(features_dim, features_dim)
        self.activation = nn.Tanh()

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # 1. 归一化 (Critical for ODE stability)
        obs_norm = self.input_norm(observations)

        # 2. 增加时间维度
        obs_sequence = obs_norm.unsqueeze(1)

        # 3. Liquid Layer
        output_sequence, _ = self.ltc_layer(obs_sequence)
        liquid_features = output_sequence.squeeze(1)

        return self.activation(self.linear(liquid_features))

# --- 使用说明 (供你参考，不需要运行) ---
# 在 Step 3 训练时，我们会这样调用它：
# policy_kwargs = dict(
#     features_extractor_class=LiquidFeaturesExtractor,
#     features_extractor_kwargs=dict(features_dim=64),
# )
# model = PPO("MlpPolicy", env, policy_kwargs=policy_kwargs, ...)