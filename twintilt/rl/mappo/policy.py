"""두 팔의 actor 묶음.

share_actor=False: 팔마다 Actor 하나. True: Actor 하나를 함께 쓰고 입력 끝에 에이전트 one-hot
2차원을 붙인다 (obs_spec 3.3절). 바깥에서는 두 경우를 같은 방식으로 쓴다.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from twintilt.envs.env_multi import ACTION_DIM_PER_AGENT, AGENTS, OBS_DIM
from twintilt.rl.mappo.networks import Actor


class MultiAgentPolicy(nn.Module):
    """에이전트 순서는 항상 AGENTS = (arm_l, arm_r)."""

    def __init__(
        self,
        share_actor: bool = False,
        hidden_sizes: Sequence[int] = (64, 64),
        log_std_init: float = 0.0,
    ) -> None:
        super().__init__()
        self.share_actor = share_actor
        in_dim = OBS_DIM + (len(AGENTS) if share_actor else 0)
        self.actors = nn.ModuleList(
            Actor(in_dim, ACTION_DIM_PER_AGENT, hidden_sizes, log_std_init)
            for _ in range(1 if share_actor else len(AGENTS))
        )

    def actor_for(self, agent_index: int) -> Actor:
        return self.actors[0 if self.share_actor else agent_index]

    def actor_input(self, obs: torch.Tensor, agent_index: int) -> torch.Tensor:
        """(B, 11) 관측에 필요하면 one-hot을 붙인다."""
        if not self.share_actor:
            return obs
        one_hot = obs.new_zeros((obs.shape[0], len(AGENTS)))
        one_hot[:, agent_index] = 1.0
        return torch.cat([obs, one_hot], dim=1)

    def distributions(self, obs: torch.Tensor) -> list[torch.distributions.Normal]:
        """(B, 에이전트, 11) → 에이전트별 행동 분포."""
        return [
            self.actor_for(i).distribution(self.actor_input(obs[:, i], i))
            for i in range(len(AGENTS))
        ]

    def sample(
        self,
        obs: torch.Tensor,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            obs: (B, 에이전트, 11)
            deterministic: True면 평균을 쓴다.
            generator: 표본 난수 (CPU). None이면 torch 전역 난수.

        Returns:
            자르기 전 행동 (B, 에이전트, 2), log_prob (B, 에이전트)
        """
        dists = self.distributions(obs)
        mean = torch.stack([d.mean for d in dists], dim=1)
        actions = mean
        if not deterministic:
            std = torch.stack([d.stddev for d in dists], dim=1)
            noise = torch.randn(mean.shape, generator=generator).to(mean.device)
            actions = mean + std * noise
        log_probs = torch.stack(
            [d.log_prob(actions[:, i]).sum(-1) for i, d in enumerate(dists)], dim=1
        )
        return actions, log_probs

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """obs (B, 에이전트, 11), actions (B, 에이전트, 2) → log_prob, 엔트로피 (B, 에이전트)."""
        log_probs, entropy, _ = self.evaluate_actions_with_mean(obs, actions)
        return log_probs, entropy

    def evaluate_actions_with_mean(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """evaluate_actions에 행동 평균 (B, 에이전트, 2)을 더해 돌려준다."""
        dists = self.distributions(obs)
        log_probs = [d.log_prob(actions[:, i]).sum(-1) for i, d in enumerate(dists)]
        entropy = [d.entropy().sum(-1) for d in dists]
        mean = [d.mean for d in dists]
        return (
            torch.stack(log_probs, dim=1),
            torch.stack(entropy, dim=1),
            torch.stack(mean, dim=1),
        )

    @torch.no_grad()
    def act(
        self,
        obs: dict[str, np.ndarray],
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        """환경 하나의 관측 dict(에이전트 → (11,))에 대한 행동.

        Returns:
            에이전트 → 자르기 전 행동 (2,), 에이전트 → log_prob
        """
        device = next(self.parameters()).device
        batch = torch.as_tensor(np.stack([obs[a] for a in AGENTS]), device=device)
        actions, log_probs = self.sample(batch[None], deterministic, generator)
        return (
            {a: actions[0, i].cpu().numpy() for i, a in enumerate(AGENTS)},
            {a: float(log_probs[0, i]) for i, a in enumerate(AGENTS)},
        )


class JointActor(nn.Module):
    """결정적 정책: 관측 (B, 11) → 행동 (B, 4) [-1, 1].

    순서는 (arm_l 높이, arm_l 손목, arm_r 높이, arm_r 손목). ONNX로 내보내 run_real이 쓸 형태다.
    """

    def __init__(self, policy: MultiAgentPolicy) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        means = [
            self.policy.actor_for(i)(self.policy.actor_input(obs, i))
            for i in range(len(AGENTS))
        ]
        return torch.cat(means, dim=1).clamp(-1.0, 1.0)
