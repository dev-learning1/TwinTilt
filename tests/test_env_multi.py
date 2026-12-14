"""멀티에이전트 환경(PettingZoo) 시험 (docs/obs_spec.md 3.3·4절)."""

import numpy as np
import pytest
from pettingzoo.test import parallel_api_test

from twintilt.envs.core import MazeTiltCore
from twintilt.envs.env_multi import AGENTS, STATE_DIM, MazeTiltMultiEnv
from twintilt.sim.maze_gen import curriculum_maze


def test_pettingzoo_parallel_api():
    parallel_api_test(MazeTiltMultiEnv(curriculum_maze(3)), num_cycles=300)


def test_spaces():
    env = MazeTiltMultiEnv()
    assert env.possible_agents == ["arm_l", "arm_r"]
    for agent in AGENTS:
        assert env.observation_space(agent).shape == (11,)
        assert env.action_space(agent).shape == (2,)
    assert env.state_space.shape == (STATE_DIM,) == (15,)


def test_agents_get_same_obs_and_team_reward():
    env = MazeTiltMultiEnv()
    obs, _ = env.reset(seed=0)
    np.testing.assert_array_equal(obs["arm_l"], obs["arm_r"])
    obs, rewards, *_ = env.step(
        {"arm_l": np.array([0.3, 0.1]), "arm_r": np.array([-0.2, 0.4])}
    )
    np.testing.assert_array_equal(obs["arm_l"], obs["arm_r"])
    assert rewards["arm_l"] == rewards["arm_r"]


def test_state_is_obs_plus_last_actions():
    env = MazeTiltMultiEnv()
    obs, _ = env.reset(seed=0)
    np.testing.assert_array_equal(
        env.state(), np.concatenate([obs["arm_l"], np.zeros(4)])
    )
    obs, *_ = env.step(
        {"arm_l": np.array([0.5, -0.25]), "arm_r": np.array([2.0, 0.75])}
    )
    state = env.state()
    assert state.shape == (15,) and state.dtype == np.float32
    np.testing.assert_array_equal(state[:11], obs["arm_l"])
    # 순서는 (arm_l 높이, arm_l 손목, arm_r 높이, arm_r 손목), 범위 밖은 [-1, 1]로 자른 값
    np.testing.assert_allclose(state[11:], [0.5, -0.25, 1.0, 0.75])


@pytest.mark.parametrize("stage", [1, 3])
def test_multi_equals_core_with_joined_action(stage):
    """같은 시드·같은 행동이면 멀티 환경과 4차원 코어(단일 환경이 쓸 것)가 같은 결과를 낸다.

    두 방식이 "같은 환경, 같은 관측, 같은 보상"을 쓰는지 확인하는 시험이다.
    """
    maze = curriculum_maze(stage)
    env = MazeTiltMultiEnv(maze)
    core = MazeTiltCore(maze)
    obs, _ = env.reset(seed=11)
    core_obs, _ = core.reset(np.random.default_rng(11))
    np.testing.assert_array_equal(obs["arm_l"], core_obs)

    rng = np.random.default_rng(5)
    for _ in range(200):
        a = rng.uniform(-1, 1, size=4)
        obs, rewards, terms, truncs, _ = env.step({"arm_l": a[:2], "arm_r": a[2:]})
        result = core.step(a)
        np.testing.assert_array_equal(obs["arm_l"], result.obs)
        assert rewards["arm_l"] == result.reward.total
        assert terms["arm_l"] == result.terminated
        assert truncs["arm_l"] == result.truncated
        if result.terminated or result.truncated:
            break


def test_episode_end_clears_agents():
    env = MazeTiltMultiEnv()
    env.reset(seed=0, options={"start_m": env.core.maze.exit_m})
    _, _, terms, _, infos = env.step({a: np.zeros(2) for a in AGENTS})
    assert all(terms.values())
    assert infos["arm_l"]["is_success"]
    assert env.agents == []
    with pytest.raises(RuntimeError):
        env.step({a: np.zeros(2) for a in AGENTS})


def test_missing_agent_action_raises():
    env = MazeTiltMultiEnv()
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step({"arm_l": np.zeros(2)})


def test_reset_options_change_maze():
    env = MazeTiltMultiEnv()
    _, infos = env.reset(seed=0, options={"maze": curriculum_maze(2)})
    assert infos["arm_l"]["maze"] == curriculum_maze(2).name
