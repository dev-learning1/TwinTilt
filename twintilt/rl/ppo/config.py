"""PPO 설정. 기본값은 configs/ppo.yaml과 같게 둔다 (CONVENTIONS.md 9.3절)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PpoConfig:
    """PPO 하이퍼파라미터. step은 환경 스텝 수(병렬 환경 합)."""

    total_steps: int = 5_000_000
    n_envs: int = 8
    n_steps: int = 256
    epochs: int = 10
    num_minibatches: int = 4
    lr: float = 3e-4
    clip_range: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ent_coef: float = 0.005
    action_bound_coef: float = 0.1
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden_sizes: tuple[int, ...] = (64, 64)
    log_std_init: float = 0.0
    subproc_env: bool = True
    eval_every_steps: int = 100_000
    eval_episodes: int = 50
    eval_seed: int = 10_000
    # best 선택 (MAPPO와 같은 규칙). 앞 단계를 잊은 체크포인트를 거르고, 선택용 미로를 보고용 평가 미로와 나눈다
    prior_stage_eval_episodes: int = 30
    best_min_prior_success: float = 0.9
    select_seed_offset: int = 2_000_000
    checkpoint_every_steps: int = 500_000
    torch_threads: int = 1

    def __post_init__(self) -> None:
        positive = (
            "total_steps",
            "n_envs",
            "n_steps",
            "epochs",
            "num_minibatches",
            "lr",
            "clip_range",
            "max_grad_norm",
            "eval_every_steps",
            "eval_episodes",
            "prior_stage_eval_episodes",
            "checkpoint_every_steps",
            "torch_threads",
        )
        for name in positive:
            if not getattr(self, name) > 0:
                raise ValueError(f"{name}은 양수여야 합니다: {getattr(self, name)}")
        if self.action_bound_coef < 0:
            raise ValueError(
                f"action_bound_coef는 0 이상이어야 합니다: {self.action_bound_coef}"
            )
        if self.select_seed_offset < 0:
            raise ValueError(
                f"select_seed_offset은 0 이상이어야 합니다: {self.select_seed_offset}"
            )
        for name in ("gamma", "gae_lambda", "best_min_prior_success"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name}은 [0, 1]이어야 합니다: {getattr(self, name)}")
        if (self.n_envs * self.n_steps) % self.num_minibatches:
            raise ValueError(
                "n_envs × n_steps가 num_minibatches로 나누어떨어져야 합니다"
            )
        if not self.hidden_sizes or min(self.hidden_sizes) <= 0:
            raise ValueError(f"hidden_sizes가 잘못되었습니다: {self.hidden_sizes}")

    @property
    def batch_size(self) -> int:
        """SB3 PPO의 미니배치 크기."""
        return self.n_envs * self.n_steps // self.num_minibatches

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PpoConfig:
        """모든 키가 정확히 있어야 한다. 빠지거나 모르는 키가 있으면 ValueError."""
        keys = {f.name for f in fields(cls)}
        if set(data) != keys:
            raise ValueError(
                f"설정 키가 다릅니다. 빠진 키: {sorted(keys - set(data))}, "
                f"모르는 키: {sorted(set(data) - keys)}"
            )
        values = dict(data)
        # yaml은 "3e-4"를 문자열로 읽으므로 기본값의 타입으로 바꾼다
        for f in fields(cls):
            if f.name == "hidden_sizes":
                values[f.name] = tuple(int(v) for v in values[f.name])
            elif isinstance(f.default, bool):
                if not isinstance(values[f.name], bool):
                    raise ValueError(f"{f.name}은 true/false여야 합니다")
            elif isinstance(f.default, (int, float)):
                values[f.name] = type(f.default)(values[f.name])
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        """yaml에 쓸 수 있는 dict."""
        data = asdict(self)
        data["hidden_sizes"] = list(self.hidden_sizes)
        return data


def load_ppo_config(path: str | Path) -> PpoConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: 설정 표가 아닙니다")  # noqa: TRY004 (설정 오류)
    return PpoConfig.from_dict(data)
