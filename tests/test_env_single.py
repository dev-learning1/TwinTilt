"""단일 에이전트 환경(Gymnasium) 시험 (docs/obs_spec.md 3·4절)."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from twintilt.envs.core import MazeTiltCore
from twintilt.envs.env_multi import MazeTiltMultiEnv
from twintilt.envs.env_single import MazeTiltSingleEnv
from twintilt.sim.maze_gen import curriculum_maze


def test_gymnasium_api():
    check_env(MazeTiltSingleEnv(curriculum_maze(3)), skip_render_check=True)


def test_spaces():
    env = MazeTiltSingleEnv()
    assert env.observation_space.shape == (11,)
    assert env.action_space.shape == (4,)
    assert env.action_space.dtype == np.float32


@pytest.mark.parametrize("stage", [1, 3])
def test_single_equals_core(stage):
    """같은 시드·같은 행동이면 단일 환경과 4차원 코어가 같은 결과를 낸다."""
    maze = curriculum_maze(stage)
    env = MazeTiltSingleEnv(maze)
    core = MazeTiltCore(maze)
    obs, _ = env.reset(seed=11)
    # Gymnasium의 np_random은 PCG64 + seed라 default_rng(seed)와 같은 수열을 낸다
    core_obs, _ = core.reset(np.random.default_rng(11))
    np.testing.assert_array_equal(obs, core_obs)

    rng = np.random.default_rng(5)
    for _ in range(200):
        a = rng.uniform(-1, 1, size=4)
        obs, reward, term, trunc, _ = env.step(a)
        result = core.step(a)
        np.testing.assert_array_equal(obs, result.obs)
        assert reward == result.reward.total
        assert term == result.terminated
        assert trunc == result.truncated
        if term or trunc:
            break


def test_single_equals_multi():
    """같은 시드·같은 행동이면 단일과 멀티가 같다 ("같은 환경, 같은 관측, 같은 보상")."""
    maze = curriculum_maze(3)
    single = MazeTiltSingleEnv(maze)
    multi = MazeTiltMultiEnv(maze)
    obs, _ = single.reset(seed=3)
    m_obs, _ = multi.reset(seed=3)
    np.testing.assert_array_equal(obs, m_obs["arm_l"])

    rng = np.random.default_rng(7)
    for _ in range(100):
        a = rng.uniform(-1, 1, size=4)
        obs, reward, term, trunc, _ = single.step(a)
        m_obs, m_rew, m_term, m_trunc, _ = multi.step({"arm_l": a[:2], "arm_r": a[2:]})
        np.testing.assert_array_equal(obs, m_obs["arm_l"])
        assert reward == m_rew["arm_l"]
        assert (term, trunc) == (m_term["arm_l"], m_trunc["arm_l"])
        if term or trunc:
            break


def test_success_at_exit_then_step_raises():
    env = MazeTiltSingleEnv()
    env.reset(seed=0, options={"start_m": env.core.maze.exit_m})
    _, _, term, trunc, info = env.step(np.zeros(4))
    assert term and not trunc
    assert info["is_success"]
    with pytest.raises(RuntimeError):
        env.step(np.zeros(4))


def test_reset_options_change_maze():
    env = MazeTiltSingleEnv()
    _, info = env.reset(seed=0, options={"maze": curriculum_maze(2)})
    assert info["maze"] == curriculum_maze(2).name


def test_wrong_action_shape_raises():
    env = MazeTiltSingleEnv()
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(np.zeros(3))


def test_render_none_without_mode():
    assert MazeTiltSingleEnv().render() is None
