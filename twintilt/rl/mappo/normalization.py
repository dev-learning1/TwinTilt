"""critic 목표값 정규화. 성공 +100 때문에 값의 범위가 크다."""

from __future__ import annotations

import torch
from torch import nn


class RunningMeanStd(nn.Module):
    """지금까지 본 값 전체의 평균·분산. 버퍼라서 state_dict에 저장된다."""

    def __init__(self, epsilon: float = 1e-4) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros((), dtype=torch.float64))
        self.register_buffer("var", torch.ones((), dtype=torch.float64))
        self.register_buffer("count", torch.tensor(epsilon, dtype=torch.float64))

    def update(self, values: torch.Tensor) -> None:
        values = values.detach().double().reshape(-1)
        n = values.numel()
        delta = values.mean() - self.mean
        total = self.count + n
        m2 = (
            self.var * self.count
            + values.var(unbiased=False) * n
            + delta**2 * self.count * n / total
        )
        self.mean += delta * n / total
        self.var.copy_(m2 / total)
        self.count.copy_(total)

    @property
    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + 1e-8)

    def normalize(self, values: torch.Tensor) -> torch.Tensor:
        return ((values - self.mean) / self.std).float()

    def denormalize(self, values: torch.Tensor) -> torch.Tensor:
        return (values * self.std + self.mean).float()
