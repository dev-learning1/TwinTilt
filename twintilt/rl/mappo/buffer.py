"""롤아웃 버퍼와 GAE(λ).

두 팔의 관측과 팀 보상이 같으므로 보상·가치는 (스텝, 환경)만 저장하고,
관측·행동·log_prob만 에이전트 축을 둔다.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch

from twintilt.envs.env_multi import ACTION_DIM_PER_AGENT, AGENTS, OBS_DIM


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    done: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """모두 (T, N) 텐서.

    Args:
        next_values: 다음 상태의 가치. 에피소드가 끝난 스텝에서는 reset 전 마지막 상태의 가치.
        terminated: 성공·판 밖이면 1. 다음 가치를 0으로 본다.
        done: 에피소드가 끝났으면 1(terminated 또는 truncated). 이득을 이어 더하지 않는다.
            truncated(시간 초과)는 next_values로 부트스트랩한다.

    Returns:
        advantages, returns (= advantages + values)
    """
    advantages = torch.zeros_like(rewards)
    last = torch.zeros_like(rewards[0])
    for t in reversed(range(rewards.shape[0])):
        delta = rewards[t] + gamma * next_values[t] * (1.0 - terminated[t]) - values[t]
        last = delta + gamma * gae_lambda * (1.0 - done[t]) * last
        advantages[t] = last
    return advantages, advantages + values


class RolloutBuffer:
    """(n_steps, n_envs) 크기의 고정 버퍼."""

    def __init__(
        self, n_steps: int, n_envs: int, critic_dim: int, device: str = "cpu"
    ) -> None:
        size = (n_steps, n_envs)
        agents = (*size, len(AGENTS))
        self.n_steps = n_steps
        self.n_envs = n_envs
        self.obs = torch.zeros((*agents, OBS_DIM), device=device)
        self.actions = torch.zeros((*agents, ACTION_DIM_PER_AGENT), device=device)
        self.log_probs = torch.zeros(agents, device=device)
        self.critic_obs = torch.zeros((*size, critic_dim), device=device)
        self.rewards = torch.zeros(size, device=device)
        self.values = torch.zeros(size, device=device)
        self.next_values = torch.zeros(size, device=device)
        self.terminated = torch.zeros(size, device=device)
        self.done = torch.zeros(size, device=device)
        self.advantages = torch.zeros(size, device=device)
        self.returns = torch.zeros(size, device=device)

    def finish(self, gamma: float, gae_lambda: float) -> None:
        self.advantages, self.returns = compute_gae(
            self.rewards,
            self.values,
            self.next_values,
            self.terminated,
            self.done,
            gamma,
            gae_lambda,
        )

    def minibatches(
        self, num_minibatches: int, rng: np.random.Generator
    ) -> Iterator[dict[str, torch.Tensor]]:
        """(스텝, 환경)을 섞어 나눈다. 같은 시점의 두 에이전트는 같은 미니배치에 있다."""
        names = ("obs", "actions", "log_probs", "critic_obs", "advantages", "returns")
        flat = {name: getattr(self, name).flatten(0, 1) for name in names}
        order = rng.permutation(self.n_steps * self.n_envs)
        for indices in np.array_split(order, num_minibatches):
            index = torch.as_tensor(indices, device=self.obs.device)
            yield {name: value[index] for name, value in flat.items()}
