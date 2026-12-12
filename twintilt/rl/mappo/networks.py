"""actor와 critic 신경망. 초기화는 Stable-Baselines3 PPO와 같게 한다 (직교 초기화)."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import torch
from torch import nn


def build_mlp(
    in_dim: int, hidden_sizes: Sequence[int], out_dim: int, out_gain: float
) -> nn.Sequential:
    """tanh 은닉층 MLP. 은닉층 이득 √2, 출력층 이득 out_gain, 편향 0."""
    layers: list[nn.Module] = []
    dims = [in_dim, *hidden_sizes]
    for i, o in itertools.pairwise(dims):
        layers += [_linear(i, o, math.sqrt(2)), nn.Tanh()]
    layers.append(_linear(dims[-1], out_dim, out_gain))
    return nn.Sequential(*layers)


def _linear(in_dim: int, out_dim: int, gain: float) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class Actor(nn.Module):
    """가우시안 정책. 평균은 MLP, log_std는 상태와 무관한 파라미터."""

    def __init__(
        self,
        in_dim: int,
        action_dim: int,
        hidden_sizes: Sequence[int] = (64, 64),
        log_std_init: float = 0.0,
    ) -> None:
        super().__init__()
        self.mean_net = build_mlp(in_dim, hidden_sizes, action_dim, out_gain=0.01)
        self.log_std = nn.Parameter(torch.full((action_dim,), float(log_std_init)))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """(B, in_dim) → 행동 평균 (B, action_dim)."""
        return self.mean_net(obs)

    def distribution(self, obs: torch.Tensor) -> torch.distributions.Normal:
        mean = self(obs)
        return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean))


class CentralCritic(nn.Module):
    """중앙 critic V(s)."""

    def __init__(self, in_dim: int, hidden_sizes: Sequence[int] = (64, 64)) -> None:
        super().__init__()
        self.net = build_mlp(in_dim, hidden_sizes, 1, out_gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, in_dim) → (B,)."""
        return self.net(x).squeeze(-1)
