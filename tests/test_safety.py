"""C++ 안전 기능의 기본값이 configs/safety.yaml과 같은지 확인한다."""

from __future__ import annotations

import numpy as np
import pytest
import twintilt_core
import yaml

from twintilt.sim.maze_model import REPO_ROOT


def test_defaults_match_yaml():
    values = yaml.safe_load((REPO_ROOT / "configs" / "safety.yaml").read_text())
    config = twintilt_core.SafetyConfig()
    for key, value in values.items():
        if "_deg" in key:
            key, value = key.replace("_deg", "_rad"), np.radians(value)
        assert getattr(config, key) == pytest.approx(value), key


def test_shared_limits_match_env_yaml():
    """safety.yaml과 env.yaml에 함께 있는 값은 같아야 한다 (학습과 실물이 같은 한계)."""
    safety = yaml.safe_load((REPO_ROOT / "configs" / "safety.yaml").read_text())
    env = yaml.safe_load((REPO_ROOT / "configs" / "env.yaml").read_text())
    for key in ("control_period_sec", "max_tilt_deg"):
        assert safety[key] == env[key], key


def test_binding_reports_stop_reason():
    safety = twintilt_core.SafetyFilter()
    stop, limited, _, joints = safety.step((0.1, 0.0), 0.0)
    assert stop == "not_started"
    assert not limited
    assert joints.shape == (2, 6)
