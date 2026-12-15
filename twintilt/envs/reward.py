"""보상 함수 (docs/obs_spec.md 7절).

PPO와 MAPPO가 같은 함수를 쓴다. MAPPO에서는 두 에이전트에게 같은 값을 준다.

    r = k·(이전 거리 − 현재 거리) − 시간 감점 − λ·(u_x² + u_y²) + 성공 보상 − 시간 초과 감점
    u = Δθ / 1°  (한 스텝 축별 기울기 변화량, ±15°로 자르기 전 값)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

# 한 스텝에 축마다 낼 수 있는 최대 기울기 변화 (obs_spec 4절)
MAX_STEP_TILT_DEG = 1.0


@dataclass(frozen=True)
class RewardConfig:
    """보상 계수. 기본값은 configs/reward.yaml과 같게 둔다. 감점도 양수로 적는다."""

    progress_coef_per_m: float = 10.0  # k (12.14 확정, obs_spec 9절 5번)
    smooth_coef: float = 0.01  # λ (12.14 확정, obs_spec 9절 5번)
    time_penalty: float = 0.01
    success_reward: float = 100.0
    timeout_penalty: float = 10.0


@dataclass(frozen=True)
class RewardTerms:
    """항목별 보상. 감점 항목은 음수다. TensorBoard에 항목별로 남길 때 쓴다."""

    progress: float
    time: float
    smooth: float
    success: float
    timeout: float

    @property
    def total(self) -> float:
        return sum(getattr(self, f.name) for f in fields(self))


def load_reward_config(path: str | Path) -> RewardConfig:
    """yaml 파일에서 계수를 읽는다. 빠지거나 모르는 키가 있으면 오류를 낸다."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    expected = {f.name for f in fields(RewardConfig)}
    if not isinstance(data, dict) or set(data) != expected:
        raise ValueError(f"{path}: 키가 {sorted(expected)}와 같아야 합니다")
    return RewardConfig(**{key: float(value) for key, value in data.items()})


def compute_reward(
    prev_path_dist_m: float,
    path_dist_m: float,
    delta_tilt_rad: Sequence[float],
    success: bool,
    timeout: bool,
    config: RewardConfig = RewardConfig(),
) -> RewardTerms:
    """한 스텝의 보상을 계산한다.

    Args:
        prev_path_dist_m: 이전 스텝의 출구까지 경로 거리 [m]. 정규화한 관측값이 아니다.
        path_dist_m: 현재 경로 거리 [m].
        delta_tilt_rad: (2,) 이번 스텝의 (Δθx, Δθy) [rad], ±15°로 자르기 전 값.
        success: 이번 스텝에 출구에 도달했는지.
        timeout: 이번 스텝에 시간 제한(1200스텝)에 닿았는지.
        config: 보상 계수.

    같은 스텝에 성공과 시간 초과가 함께 참이면 성공으로 본다.
    """
    delta_x_rad, delta_y_rad = delta_tilt_rad
    values = (prev_path_dist_m, path_dist_m, delta_x_rad, delta_y_rad)
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"보상 입력에 NaN 또는 inf가 있습니다: {values}")

    max_step_rad = math.radians(MAX_STEP_TILT_DEG)
    u_x = delta_x_rad / max_step_rad
    u_y = delta_y_rad / max_step_rad

    return RewardTerms(
        progress=config.progress_coef_per_m * (prev_path_dist_m - path_dist_m),
        time=-config.time_penalty,
        smooth=-config.smooth_coef * (u_x**2 + u_y**2),
        success=config.success_reward if success else 0.0,
        timeout=-config.timeout_penalty if timeout and not success else 0.0,
    )
