"""행동 평균 감점을 더한 SB3 PPO. 감점 식은 MAPPO(`twintilt/rl/mappo/trainer.py`)와 같다."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.utils import explained_variance


def action_bound_penalty(mean: torch.Tensor) -> torch.Tensor:
    """행동 평균이 [-1, 1] 밖으로 나간 만큼의 제곱 평균. 안쪽이면 0."""
    excess = (mean.abs() - 1.0).clamp(min=0.0)
    return (excess**2).mean()


class BoundedPPO(PPO):
    """손실에 `action_bound_coef` × 행동 평균 감점을 더한다. 계수가 0이면 SB3 PPO와 같다.

    저장한 zip은 보통의 `PPO.load`로도 읽힌다 (평가, ONNX 변환).
    """

    def __init__(
        self, *args: Any, action_bound_coef: float = 0.0, **kwargs: Any
    ) -> None:
        super().__init__(*args, **kwargs)
        self.action_bound_coef = action_bound_coef

    def train(self) -> None:
        """SB3 2.9 `PPO.train`에 감점만 더했다. 우리가 쓰지 않는 clip_range_vf와 target_kl은 지원하지 않는다."""
        if self.action_bound_coef == 0:
            super().train()
            return
        if self.clip_range_vf is not None or self.target_kl is not None:
            raise NotImplementedError(
                "행동 평균 감점은 clip_range_vf, target_kl과 함께 쓸 수 없습니다"
            )
        policy = self.policy
        policy.set_training_mode(True)
        self._update_learning_rate(policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)

        policy_losses, value_losses, entropy_losses = [], [], []
        penalties, clip_fractions = [], []
        for _ in range(self.n_epochs):
            approx_kls = []
            for batch in self.rollout_buffer.get(self.batch_size):
                distribution = policy.get_distribution(batch.observations)
                log_prob = distribution.log_prob(batch.actions)
                values = policy.predict_values(batch.observations).flatten()
                advantages = batch.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (
                        advantages.std() + 1e-8
                    )
                log_ratio = log_prob - batch.old_log_prob
                ratio = torch.exp(log_ratio)
                clipped = torch.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -torch.min(
                    advantages * ratio, advantages * clipped
                ).mean()
                value_loss = torch.nn.functional.mse_loss(batch.returns, values)
                entropy_loss = -torch.mean(distribution.entropy())
                penalty = action_bound_penalty(distribution.distribution.mean)
                loss = (
                    policy_loss
                    + self.ent_coef * entropy_loss
                    + self.vf_coef * value_loss
                    + self.action_bound_coef * penalty
                )

                policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), self.max_grad_norm)
                policy.optimizer.step()

                with torch.no_grad():
                    approx_kls.append(((ratio - 1) - log_ratio).mean().item())
                    clip_fractions.append(
                        ((ratio - 1).abs() > clip_range).float().mean().item()
                    )
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropy_losses.append(entropy_loss.item())
                penalties.append(penalty.item())
            self._n_updates += 1

        # SB3와 같은 이름으로 남긴다. PpoTrainer가 이 값을 읽어 손실 태그로 기록한다
        record = self.logger.record
        record("train/entropy_loss", np.mean(entropy_losses))
        record("train/policy_gradient_loss", np.mean(policy_losses))
        record("train/value_loss", np.mean(value_losses))
        record("train/action_bound_penalty", np.mean(penalties))
        record("train/approx_kl", np.mean(approx_kls))
        record("train/clip_fraction", np.mean(clip_fractions))
        record("train/loss", loss.item())
        record(
            "train/explained_variance",
            explained_variance(
                self.rollout_buffer.values.flatten(),
                self.rollout_buffer.returns.flatten(),
            ),
        )
        record("train/std", torch.exp(policy.log_std).mean().item())
        record("train/n_updates", self._n_updates, exclude="tensorboard")
        record("train/clip_range", clip_range)
