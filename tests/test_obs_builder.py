"""C++ obs_builder 바인딩이 docs/obs_spec.md 3절 식과 같은 값을 내는지 확인한다.

아래 `_spec_observation`은 시험용 정답 계산이다. 학습 코드는 이것을 쓰지 않고 twintilt_core.ObsBuilder를 쓴다.
"""

import math
from pathlib import Path

import numpy as np
import pytest
import twintilt_core
import yaml

from twintilt.envs.obs import load_env_config, make_obs_config

ROOT = Path(__file__).resolve().parents[1]
ENV_YAML = ROOT / "configs" / "env.yaml"
REAL_MAZE = ROOT / "configs" / "mazes" / "real.yaml"


def _spec_observation(pos, prev_pos, tilt, prev_tilt, exit_m, d_max, cfg):
    """obs_spec 3절 표를 그대로 옮긴 정답 계산 (벽 없는 판 거리맵 기준)."""
    pos, tilt, exit_m = np.asarray(pos), np.asarray(tilt), np.asarray(exit_m)
    half = np.asarray(cfg["board_size_m"]) / 2.0
    dt = cfg["control_period_sec"]
    vel = np.zeros(2) if prev_pos is None else (pos - np.asarray(prev_pos)) / dt
    rate = np.zeros(2) if prev_tilt is None else (tilt - np.asarray(prev_tilt)) / dt
    to_exit = exit_m - pos
    dist = float(np.linalg.norm(to_exit))
    return np.concatenate(
        [
            pos / half,
            np.clip(vel / cfg["ball_vel_scale_mps"], -1.0, 1.0),
            tilt / cfg["max_tilt_rad"],
            np.clip(rate / cfg["tilt_rate_scale_rad_per_sec"], -1.0, 1.0),
            to_exit / dist,
            [dist / d_max],
        ]
    ).astype(np.float32)


@pytest.fixture
def setup():
    env_cfg = load_env_config(ENV_YAML)
    maze = yaml.safe_load(REAL_MAZE.read_text(encoding="utf-8"))
    config = make_obs_config(env_cfg, maze["board_size_m"])
    exit_m = np.asarray(maze["exit_m"])
    d_max = 0.6
    query = twintilt_core.testing.EmptyBoardPathQuery(exit_m, d_max)
    builder = twintilt_core.ObsBuilder(config, query)
    cfg = {
        "board_size_m": maze["board_size_m"],
        "control_period_sec": env_cfg["control_period_sec"],
        "ball_vel_scale_mps": env_cfg["obs"]["ball_vel_scale_mps"],
        "max_tilt_rad": math.radians(env_cfg["max_tilt_deg"]),
        "tilt_rate_scale_rad_per_sec": math.radians(
            env_cfg["obs"]["tilt_rate_scale_deg_per_sec"]
        ),
    }
    return builder, exit_m, d_max, cfg


def test_matches_spec_over_random_episode(setup):
    builder, exit_m, d_max, cfg = setup
    rng = np.random.default_rng(0)
    prev_pos = prev_tilt = None
    pos = np.array([0.1208, 0.110])
    tilt = np.zeros(2)
    builder.reset()
    for _ in range(200):
        obs = builder.build(pos, tilt)
        expected = _spec_observation(pos, prev_pos, tilt, prev_tilt, exit_m, d_max, cfg)
        assert obs.dtype == np.float32
        assert obs.shape == (twintilt_core.OBS_DIM,)
        np.testing.assert_allclose(obs, expected, rtol=0, atol=1e-6)
        prev_pos, prev_tilt = pos, tilt
        # 큰 이동도 섞어 자르기(clip)까지 확인한다
        pos = np.clip(pos + rng.normal(0.0, 0.03, 2), [-0.13, -0.126], [0.13, 0.126])
        tilt = np.clip(tilt + rng.normal(0.0, math.radians(1.5), 2), -0.26, 0.26)


def test_reset_zeroes_rates(setup):
    builder, *_ = setup
    builder.build([0.0, 0.0], [0.0, 0.0])
    builder.reset()
    obs = builder.build([0.05, 0.05], [0.1, 0.1])
    assert obs[2:4].tolist() == [0.0, 0.0]
    assert obs[6:8].tolist() == [0.0, 0.0]


def test_nan_input_raises(setup):
    builder, *_ = setup
    with pytest.raises(ValueError):
        builder.build([math.nan, 0.0], [0.0, 0.0])


def test_cpp_defaults_match_config_files():
    """C++ ObsConfig 기본값 = configs/env.yaml + real.yaml 판 크기 (CONVENTIONS 9.3절)."""
    maze = yaml.safe_load(REAL_MAZE.read_text(encoding="utf-8"))
    from_files = make_obs_config(load_env_config(ENV_YAML), maze["board_size_m"])
    default = twintilt_core.ObsConfig()
    for name in (
        "ball_vel_scale_mps",
        "max_tilt_rad",
        "tilt_rate_scale_rad_per_sec",
        "control_period_sec",
    ):
        assert getattr(default, name) == pytest.approx(
            getattr(from_files, name), abs=1e-15
        ), name
    np.testing.assert_allclose(
        default.board_size_m, from_files.board_size_m, atol=1e-15
    )


def test_invalid_setup_raises():
    query = twintilt_core.testing.EmptyBoardPathQuery([0.0, 0.0], 0.5)
    config = twintilt_core.ObsConfig()
    config.control_period_sec = 0.0
    with pytest.raises(ValueError):
        twintilt_core.ObsBuilder(config, query)
    with pytest.raises(ValueError):
        load_env_config(ROOT / "configs" / "reward.yaml")
