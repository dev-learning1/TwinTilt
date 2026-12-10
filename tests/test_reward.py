import math
from pathlib import Path

import pytest

from twintilt.envs.reward import RewardConfig, compute_reward, load_reward_config

ONE_DEG = math.radians(1.0)
CONFIG_PATH = Path(__file__).parents[1] / "configs" / "reward.yaml"


def step(prev=0.5, now=0.5, delta=(0.0, 0.0), success=False, timeout=False):
    return compute_reward(prev, now, delta, success, timeout)


def test_standing_still_costs_only_time():
    assert step().total == pytest.approx(-0.01)


def test_progress_is_positive_when_closer_and_negative_when_farther():
    assert step(prev=0.50, now=0.48).progress == pytest.approx(0.2)
    assert step(prev=0.48, now=0.50).progress == pytest.approx(-0.2)


def test_smooth_penalty_uses_tilt_normalized_by_one_degree():
    assert step(delta=(ONE_DEG, -ONE_DEG)).smooth == pytest.approx(-0.02)
    assert step(delta=(0.5 * ONE_DEG, 0.0)).smooth == pytest.approx(-0.0025)


def test_success_and_timeout():
    assert step(success=True).total == pytest.approx(99.99)
    assert step(timeout=True).total == pytest.approx(-10.01)


def test_success_wins_over_timeout():
    terms = step(success=True, timeout=True)
    assert terms.success == 100.0
    assert terms.timeout == 0.0


def test_non_finite_input_is_rejected():
    with pytest.raises(ValueError):
        step(now=math.nan)


def test_yaml_matches_code_defaults():
    assert load_reward_config(CONFIG_PATH) == RewardConfig()


def test_yaml_with_wrong_keys_is_rejected(tmp_path):
    path = tmp_path / "reward.yaml"
    path.write_text("progress_coef: 1.0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_reward_config(path)
