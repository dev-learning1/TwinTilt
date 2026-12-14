"""공통 환경 코어(MazeTiltCore)와 행동 변환 바인딩 시험 (docs/obs_spec.md 4~7절)."""

import math

import mujoco
import numpy as np
import pytest
import twintilt_core

from twintilt.envs.core import ENV_YAML, MazeTiltCore, make_tilt_action_config
from twintilt.envs.obs import load_env_config
from twintilt.envs.reward import compute_reward
from twintilt.sim.maze_gen import curriculum_maze

DEG = math.pi / 180.0


@pytest.fixture(scope="module")
def env_config():
    return load_env_config(ENV_YAML)


@pytest.fixture
def core():
    return MazeTiltCore()  # 커리큘럼 1단계 (벽 없는 판)


# ── 행동 변환 (C++ tilt_action 바인딩) ──────────────────────────


def test_tilt_action_config_matches_yaml(env_config):
    config = make_tilt_action_config(env_config)
    defaults = twintilt_core.TiltActionConfig()
    # C++ 기본값과 env.yaml 값이 같다 (CONVENTIONS.md 9.3절)
    assert config.max_step_tilt_rad == pytest.approx(defaults.max_step_tilt_rad)
    assert config.max_tilt_rad == pytest.approx(defaults.max_tilt_rad)
    assert config.handle_span_m == pytest.approx(defaults.handle_span_m)


def test_delta_tilt_matches_spec_formula(env_config):
    """obs_spec 4절 식을 그대로 옮긴 정답 계산과 비교한다."""
    config = make_tilt_action_config(env_config)
    L = config.handle_span_m
    rng = np.random.default_rng(0)
    for a in rng.uniform(-1, 1, size=(50, 4)):
        dh_l = a[0] * (L / 2) * math.sin(1 * DEG)
        dh_r = a[2] * (L / 2) * math.sin(1 * DEG)
        expected = [(dh_l - dh_r) / L, (a[1] * DEG + a[3] * DEG) / 2]
        got = twintilt_core.delta_tilt_from_action(a, config)
        np.testing.assert_allclose(got, expected, atol=1e-15)


def test_delta_tilt_rejects_nan(env_config):
    config = make_tilt_action_config(env_config)
    with pytest.raises(ValueError):
        twintilt_core.delta_tilt_from_action([np.nan, 0, 0, 0], config)


def test_accumulate_clips_to_max_tilt(env_config):
    config = make_tilt_action_config(env_config)
    out = twintilt_core.accumulate_tilt_target(
        [14.9 * DEG, 0.0], [1 * DEG, -1 * DEG], config
    )
    np.testing.assert_allclose(out, [15 * DEG, -1 * DEG])


# ── 에피소드 ────────────────────────────────────────────────


def test_reset_puts_ball_near_start_level_board(core):
    rng = np.random.default_rng(0)
    obs, info = core.reset(rng)
    assert obs.shape == (11,) and obs.dtype == np.float32
    start = np.asarray(core.maze.start_m)
    assert np.all(np.abs(info["ball_pos_m"] - start) <= 0.003 + 1e-6)
    np.testing.assert_allclose(core.tilt_rad(), 0.0, atol=1e-12)
    np.testing.assert_allclose(obs[2:8], 0.0)  # 첫 스텝 속도·기울기·각속도는 0
    assert info["path_dist_m"] > 0


def test_same_seed_same_trajectory():
    a, b = MazeTiltCore(), MazeTiltCore()
    actions = np.random.default_rng(1).uniform(-1, 1, size=(40, 4))
    obs_a, _ = a.reset(np.random.default_rng(7))
    obs_b, _ = b.reset(np.random.default_rng(7))
    np.testing.assert_array_equal(obs_a, obs_b)
    for act in actions:
        ra, rb = a.step(act), b.step(act)
        np.testing.assert_array_equal(ra.obs, rb.obs)
        assert ra.reward == rb.reward


@pytest.mark.parametrize(
    "action, axis, sign",
    [
        ([1, 0, -1, 0], 0, +1),  # pitch +: 왼쪽 올림·오른쪽 내림 → 공이 +X로
        ([-1, 0, 1, 0], 0, -1),
        ([0, 1, 0, 1], 1, +1),  # roll +: 두 손목 같은 방향 → 공이 +Y로
        ([0, -1, 0, -1], 1, -1),
    ],
)
def test_tilt_sign_moves_ball(core, action, axis, sign):
    """obs_spec 1절: 기울기 값이 +이면 공이 + 방향으로 간다."""
    core.reset(np.random.default_rng(0), start_m=(0.0, 0.0))
    start = core.ball_pos_m.copy()
    for _ in range(15):
        result = core.step(action)
    moved = core.ball_pos_m - start
    assert sign * moved[axis] > 0.01
    assert sign * result.info["tilt_target_rad"][axis] > 0
    assert sign * core.tilt_rad()[axis] > 0  # 측정 기울기(관절 각도)도 같은 부호


def test_target_tilt_accumulates_and_clips(core):
    core.reset(np.random.default_rng(0))
    result = core.step([1, 1, -1, 1])
    np.testing.assert_allclose(
        result.info["delta_tilt_rad"], [math.sin(DEG), DEG], atol=1e-12
    )
    for _ in range(30):
        result = core.step([1, 1, -1, 1])
    np.testing.assert_allclose(result.info["tilt_target_rad"], [15 * DEG, 15 * DEG])


def test_reward_matches_reward_module(core):
    """보상은 reward.py가 계산한다: 이전·현재 경로 거리 [m]와 자르기 전 Δθ."""
    core.reset(np.random.default_rng(0))
    prev = core.path_dist_m
    result = core.step([0.5, -0.3, -0.2, 0.1])
    expected = compute_reward(
        prev,
        core.path_dist_m,
        result.info["delta_tilt_rad"],
        success=False,
        timeout=False,
        config=core.reward_config,
    )
    assert result.reward == expected


def test_success_when_ball_reaches_exit(core):
    core.reset(np.random.default_rng(0), start_m=core.maze.exit_m)
    result = core.step([0, 0, 0, 0])
    assert result.terminated and not result.truncated
    assert result.info["is_success"]
    assert result.info["exit_entry_speed_mps"] < 0.01  # 정지 상태로 들어간 것으로 본다
    assert result.reward.success == core.reward_config.success_reward
    with pytest.raises(RuntimeError):
        core.step([0, 0, 0, 0])  # 끝난 뒤에는 reset 필요


def test_timeout_after_max_steps(core):
    core.reset(np.random.default_rng(0))
    for i in range(core.episode_config.max_steps):
        result = core.step([0, 0, 0, 0])
        if i < core.episode_config.max_steps - 1:
            assert not (result.terminated or result.truncated)
    assert result.truncated and not result.terminated
    assert result.reward.timeout == -core.reward_config.timeout_penalty
    assert result.info["step"] == 1200


def _place_ball(core, xy_m, vel_xy_mps=(0.0, 0.0)):
    """판이 수평일 때 공을 판 좌표 xy_m에 놓고 속도를 준다 (회전 없음)."""
    origin = core.data.site("board_origin").xpos
    qadr = core.model.joint("ball_free").qposadr[0]
    vadr = core.model.joint("ball_free").dofadr[0]
    core.data.qpos[qadr : qadr + 2] = origin[:2] + np.asarray(xy_m)
    core.data.qvel[vadr : vadr + 6] = [*vel_xy_mps, 0, 0, 0, 0]
    mujoco.mj_forward(core.model, core.data)


def test_fast_entry_fails_then_slow_reentry_succeeds(core):
    """출구 원에 들어가는 순간 속도로 판정한다. 빠르면 실패로 끝내지 않고, 나갔다가 천천히 다시 들어오면 성공 (obs_spec 6절)."""
    cap = core.episode_config.success_max_speed_mps
    ex, ey = core.maze.exit_m
    r = core.maze.exit_radius_m
    core.reset(np.random.default_rng(0))

    # 원 밖에서 출구 쪽으로 빠르게 굴린다
    _place_ball(core, (ex + r + 0.005, ey), (-0.8, 0.0))
    result = core.step([0, 0, 0, 0])
    entry = result.info["exit_entry_speed_mps"]
    assert entry > cap
    assert not result.info["is_success"] and not result.terminated

    # 원 밖으로 옮겨 한 스텝 (원 밖으로 나간 것으로 기록)
    _place_ball(core, (ex + r + 0.020, ey))
    result = core.step([0, 0, 0, 0])
    assert result.info["exit_entry_speed_mps"] is None
    assert not result.terminated

    # 천천히 다시 들어간다
    _place_ball(core, (ex + r + 0.002, ey), (-0.1, 0.0))
    for _ in range(5):
        result = core.step([0, 0, 0, 0])
        if result.terminated:
            break
    assert result.info["is_success"]
    assert result.info["exit_entry_speed_mps"] <= cap


def test_wall_brake_in_exit_is_not_success():
    """실제 미로 출구 모서리: 빠르게 들어가 외벽에 튕겨 느려져도 성공이 아니다 (12.14 벽 브레이크 문제)."""
    core = MazeTiltCore(curriculum_maze(3))
    ex, ey = core.maze.exit_m
    r = core.maze.exit_radius_m
    core.reset(np.random.default_rng(0))
    _place_ball(core, (ex + r + 0.003, ey), (-0.6, 0.0))  # 왼쪽 외벽 쪽으로
    speeds = []
    for _ in range(10):
        result = core.step([0, 0, 0, 0])
        speeds.append(result.info["exit_entry_speed_mps"])
        assert not result.info["is_success"]
    assert speeds[0] > core.episode_config.success_max_speed_mps


def test_maze_switch_on_reset(core):
    """커리큘럼: reset에 미로를 넘기면 모델과 거리맵을 다시 만든다."""
    core.reset(np.random.default_rng(0))
    empty_d = core.path_dist_m
    l_maze = curriculum_maze(2)
    _, info = core.reset(np.random.default_rng(0), maze=l_maze)
    assert info["maze"] == l_maze.name
    assert core.path_dist_m > empty_d  # L자 벽을 돌아가야 하므로 경로가 길다
    assert core.model.ngeom > MazeTiltCore().model.ngeom  # 벽 geom이 붙었다


def test_ball_stays_on_board_with_random_actions():
    """외벽이 있으므로 무작위 행동에도 판 밖으로 나가지 않는다 (나가면 버그, obs_spec 6절)."""
    core = MazeTiltCore(curriculum_maze(3))
    rng = np.random.default_rng(3)
    core.reset(rng)
    for _ in range(400):
        result = core.step(rng.uniform(-1, 1, size=4))
        assert not result.info["ball_off_board"]
        assert np.all(np.abs(result.obs[:2]) <= 1.0)
        if result.terminated or result.truncated:
            core.reset(rng)


def test_bad_action_shape(core):
    core.reset(np.random.default_rng(0))
    with pytest.raises(ValueError):
        core.step([0, 0])
