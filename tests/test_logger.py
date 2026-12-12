"""학습 기록(twintilt.rl.logger) 시험."""

import inspect
import math
from dataclasses import dataclass

import numpy as np
import pytest
import yaml

from twintilt.envs import ENV_VERSION
from twintilt.envs.core import InfoKeys, MazeTiltCore
from twintilt.envs.env_multi import AGENTS, MazeTiltMultiEnv
from twintilt.envs.reward import RewardTerms
from twintilt.rl.logger import (
    InMemoryWriter,
    MappoLoggerAdapter,
    RecentMean,
    RunLogger,
    Tags,
    load_logger_config,
)
from twintilt.sim.maze_model import REPO_ROOT

DEG = math.pi / 180.0


def make_info(terms, *, delta_deg=(0.6, 0.8), success=False, off_board=False):
    return {
        InfoKeys.REWARD_TERMS: terms,
        InfoKeys.DELTA_TILT_RAD: np.array(delta_deg) * DEG,
        InfoKeys.IS_SUCCESS: success,
        InfoKeys.BALL_OFF_BOARD: off_board,
    }


def make_logger(tmp_path, **kwargs):
    kwargs.setdefault("writer", InMemoryWriter())
    return RunLogger("mappo", "E-01", 0, {"lr": 3e-4}, root=tmp_path, **kwargs)


def test_run_directory_files(tmp_path):
    config = {"lr": 3e-4, "name": "시험", "sizes": [64, 64]}
    with RunLogger("ppo", "E-05", 2, config, root=tmp_path) as logger:
        path = logger.run_dir.path
    assert path == tmp_path / "ppo" / f"env-v{ENV_VERSION}" / "E-05_s2"
    assert yaml.safe_load((path / "config.yaml").read_text(encoding="utf-8")) == config
    revision = (path / "git_rev.txt").read_text().strip().removesuffix("-dirty")
    assert len(revision) == 40 and int(revision, 16) >= 0


def test_existing_run_is_not_overwritten(tmp_path):
    make_logger(tmp_path).close()
    with pytest.raises(FileExistsError):
        make_logger(tmp_path)


@pytest.mark.parametrize("algo", ["sac", "PPO", ""])
def test_invalid_algo_raises(tmp_path, algo):
    with pytest.raises(ValueError):
        RunLogger(algo, "E-01", 0, {}, root=tmp_path, writer=InMemoryWriter())
    assert not any(tmp_path.iterdir())


def test_two_episodes_tags_and_values(tmp_path):
    writer = InMemoryWriter()
    first = RewardTerms(progress=0.2, time=-0.01, smooth=-0.02, success=0, timeout=0)
    last = RewardTerms(progress=0.1, time=-0.01, smooth=0, success=100, timeout=0)
    fail = RewardTerms(progress=-0.1, time=-0.01, smooth=0, success=0, timeout=-10)
    with make_logger(tmp_path, writer=writer) as logger:
        logger.record(make_info(first), False, 1)
        logger.record(make_info(last, delta_deg=(0, 0), success=True), True, 2)
        logger.record(make_info(fail, off_board=True), True, 3)
    assert writer.closed

    total = writer.values(Tags.TRAIN_EPISODE_REWARD)
    assert total == pytest.approx([first.total + last.total, fail.total])
    parts = [writer.values(Tags.reward(n)) for n in RewardTerms.__dataclass_fields__]
    assert [sum(column) for column in zip(*parts)] == pytest.approx(total)
    assert writer.values(Tags.TRAIN_EPISODE_LENGTH) == [2.0, 1.0]
    assert writer.values(Tags.TRAIN_SUCCESS_RATE) == [1.0, 0.5]
    assert writer.values(Tags.ENV_TILT_CHANGE_MEAN_DEG) == pytest.approx([0.5, 1.0])
    assert writer.values(Tags.ENV_BALL_OFF_BOARD) == [0.0, 1.0]
    assert {s for t, _, s in writer.records if t == Tags.TRAIN_EPISODE_REWARD} == {2, 3}


def test_success_window(tmp_path):
    writer = InMemoryWriter()
    terms = RewardTerms(0, 0, 0, 0, 0)
    logger = make_logger(tmp_path, writer=writer, success_window=2)
    for step, success in enumerate([True, False, False]):
        logger.record(make_info(terms, success=success), True, step)
    assert writer.values(Tags.TRAIN_SUCCESS_RATE) == [1.0, 0.5, 0.0]
    assert math.isnan(RecentMean(3).mean)


def test_environments_are_kept_apart(tmp_path):
    writer = InMemoryWriter()
    logger = make_logger(tmp_path, writer=writer)
    one = RewardTerms(1, 0, 0, 0, 0)
    ten = RewardTerms(10, 0, 0, 0, 0)
    logger.on_step(make_info(one), 1, env_index=0)
    logger.on_step(make_info(ten), 2, env_index=1)
    logger.on_step(make_info(one), 3, env_index=0)
    logger.on_episode_end(4, env_index=1)
    logger.on_episode_end(5, env_index=0)
    assert writer.values(Tags.TRAIN_EPISODE_REWARD) == [10.0, 2.0]
    assert writer.values(Tags.TRAIN_EPISODE_LENGTH) == [1.0, 2.0]
    with pytest.raises(RuntimeError):
        logger.on_episode_end(6, env_index=0)


def test_new_reward_term_gets_its_own_tag(tmp_path):
    @dataclass(frozen=True)
    class ExtendedTerms(RewardTerms):
        null_action: float = 0.0

    writer = InMemoryWriter()
    logger = make_logger(tmp_path, writer=writer)
    terms = ExtendedTerms(1, 0, 0, 0, 0, null_action=-0.25)
    logger.record(make_info(terms), True, 1)
    assert writer.values(Tags.reward("null_action")) == [-0.25]
    assert writer.values(Tags.TRAIN_EPISODE_REWARD) == [0.75]


def test_tensorboard_file_can_be_read_back(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from tensorboard.util import tensor_util

    with RunLogger("ppo", "E-02", 0, {}, root=tmp_path) as logger:
        logger.record(make_info(RewardTerms(1, 0, 0, 100, 0), success=True), True, 7)
        logger.log_scalar(Tags.LOSS_POLICY, 0.5, 7)
        path = logger.run_dir.path

    events = EventAccumulator(str(path))
    events.Reload()
    tags = set(events.Tags()["tensors"])
    assert {
        Tags.TRAIN_EPISODE_REWARD,
        Tags.TRAIN_SUCCESS_RATE,
        Tags.reward("progress"),
        Tags.LOSS_POLICY,
    } <= tags
    event = events.Tensors(Tags.TRAIN_EPISODE_REWARD)[0]
    assert event.step == 7
    assert float(tensor_util.make_ndarray(event.tensor_proto)) == pytest.approx(101.0)


def test_real_multi_env_episode(tmp_path):
    writer = InMemoryWriter()
    env = MazeTiltMultiEnv()
    rng = np.random.default_rng(0)
    env.reset(seed=0)
    total, steps = 0.0, 0
    with make_logger(tmp_path, writer=writer) as logger:
        adapter = MappoLoggerAdapter(logger)
        while env.agents:
            actions = {a: rng.uniform(-1, 1, 2) for a in AGENTS}
            _, rewards, terminations, truncations, infos = env.step(actions)
            steps += 1
            total += rewards[AGENTS[0]]
            adapter.on_step(infos, terminations, truncations, steps)
    assert writer.values(Tags.TRAIN_EPISODE_LENGTH) == [float(steps)]
    assert writer.values(Tags.TRAIN_EPISODE_REWARD) == pytest.approx([total])


def test_defaults_match_logger_yaml():
    from_file = load_logger_config(REPO_ROOT / "configs" / "logger.yaml")
    parameters = inspect.signature(RunLogger).parameters
    assert from_file == {key: parameters[key].default for key in from_file}


def test_sb3_callback_records_episodes(tmp_path):
    pytest.importorskip("stable_baselines3")
    import gymnasium as gym
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    from twintilt.envs.core import make_episode_config
    from twintilt.rl.logger import RunLoggerCallback

    class ShortSingleEnv(gym.Env):
        """시험용 4차원 환경. 실제 env_single.py는 팀원 A가 만든다."""

        observation_space = gym.spaces.Box(-1.0, 1.0, (11,), np.float32)
        action_space = gym.spaces.Box(-1.0, 1.0, (4,), np.float32)

        def __init__(self):
            self.core = MazeTiltCore()
            config = dict(self.core.env_config)
            config["episode"] = {**config["episode"], "max_steps": 50}
            self.core.episode_config = make_episode_config(config)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return self.core.reset(self.np_random)

        def step(self, action):
            r = self.core.step(action)
            return r.obs, r.reward.total, r.terminated, r.truncated, r.info

    writer = InMemoryWriter()
    env = DummyVecEnv([ShortSingleEnv, ShortSingleEnv])
    with make_logger(tmp_path, writer=writer) as logger:
        model = PPO("MlpPolicy", env, n_steps=128, batch_size=64, n_epochs=1, seed=0)
        model.learn(256, callback=RunLoggerCallback(logger))
    lengths = writer.values(Tags.TRAIN_EPISODE_LENGTH)
    # 환경 2개 × 128스텝, 에피소드 50스텝 → 환경마다 2번씩 끝난다
    assert lengths == [50.0] * 4
    steps = [s for t, _, s in writer.records if t == Tags.TRAIN_EPISODE_LENGTH]
    assert steps == [100, 100, 200, 200]
