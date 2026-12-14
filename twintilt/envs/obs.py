"""관측 설정 읽기 (docs/obs_spec.md 3절).

관측 계산 자체는 C++ `obs_builder`(`twintilt_core.ObsBuilder`) 한 곳에서 한다 (CONVENTIONS.md 7.3절).
여기서는 설정 파일(deg 단위)을 읽어 SI 단위의 `twintilt_core.ObsConfig`로 바꾸기만 한다.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import twintilt_core
import yaml

ENV_CONFIG_KEYS = {"control_period_sec", "max_tilt_deg", "obs", "action", "episode"}
# 하위 표마다 있어야 하는 키
SECTION_KEYS = {
    "obs": {"ball_vel_scale_mps", "tilt_rate_scale_deg_per_sec"},
    "action": {"max_step_tilt_deg", "handle_span_m"},
    "episode": {"max_steps", "start_noise_m", "success_max_speed_mps"},
}
OBS_CONFIG_KEYS = SECTION_KEYS["obs"]


def load_env_config(path: str | Path) -> dict[str, Any]:
    """configs/env.yaml을 읽는다. 빠지거나 모르는 키가 있으면 ValueError."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != ENV_CONFIG_KEYS:
        raise ValueError(
            f"{path}: 최상위 키가 {sorted(ENV_CONFIG_KEYS)}와 같아야 합니다"
        )
    for section, keys in SECTION_KEYS.items():
        if not isinstance(data[section], dict) or set(data[section]) != keys:
            raise ValueError(f"{path}: {section} 키가 {sorted(keys)}와 같아야 합니다")
    return data


def make_obs_config(
    env_config: dict[str, Any], board_size_m: Sequence[float]
) -> twintilt_core.ObsConfig:
    """설정과 미로의 판 크기로 ObsConfig를 만든다.

    Args:
        env_config: load_env_config 결과.
        board_size_m: (2,) 미로 파일의 board_size_m, 판 안쪽 [X, Y] [m].
    """
    config = twintilt_core.ObsConfig()
    config.board_size_m = [float(v) for v in board_size_m]
    config.ball_vel_scale_mps = float(env_config["obs"]["ball_vel_scale_mps"])
    config.max_tilt_rad = math.radians(float(env_config["max_tilt_deg"]))
    config.tilt_rate_scale_rad_per_sec = math.radians(
        float(env_config["obs"]["tilt_rate_scale_deg_per_sec"])
    )
    config.control_period_sec = float(env_config["control_period_sec"])
    return config
