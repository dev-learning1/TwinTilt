"""커리큘럼 스케줄러(twintilt.rl.curriculum) 시험."""

import dataclasses
import warnings

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from twintilt.envs.env_multi import MazeTiltMultiEnv
from twintilt.envs.env_single import MazeTiltSingleEnv
from twintilt.envs.obs import load_env_config
from twintilt.rl.curriculum import (
    CURRICULUM_YAML,
    LEVEL_KEY,
    CurriculumConfig,
    CurriculumEnv,
    CurriculumScheduler,
    Level,
    MazeSampler,
    load_curriculum_config,
)
from twintilt.rl.logger import InMemoryWriter, RunLogger, Tags
from twintilt.rl.mappo.curriculum_env import CurriculumMultiEnv
from twintilt.rl.ppo.config import PpoConfig
from twintilt.rl.ppo.trainer import LAST_CHECKPOINT, PpoTrainer, load_checkpoint_meta
from twintilt.sim.maze_gen import curriculum_maze, start_along_path
from twintilt.sim.maze_model import REPO_ROOT

SMALL = CurriculumConfig(
    levels=(Level(1), Level(2), Level(3, 0.5)),
    promote_success_rate=0.8,
    window_episodes=5,
    min_episodes=5,
    review_prob=0.0,
)


def test_yaml_matches_defaults():
    assert load_curriculum_config(CURRICULUM_YAML) == CurriculumConfig()


def test_config_round_trip_and_rejects_bad_values():
    config = CurriculumConfig()
    assert CurriculumConfig.from_dict(config.to_dict()) == config
    data = config.to_dict()
    with pytest.raises(ValueError):
        CurriculumConfig.from_dict({**data, "typo": 1})
    with pytest.raises(ValueError):
        CurriculumConfig.from_dict({**data, "levels": [{"stage": 5}]})
    with pytest.raises(ValueError):
        CurriculumConfig.from_dict(
            {**data, "levels": [{"stage": 3, "start_fraction": 0}]}
        )
    with pytest.raises(ValueError):
        CurriculumConfig.from_dict({**data, "min_episodes": 10})  # window 100보다 작다
    with pytest.raises(ValueError):
        CurriculumConfig.from_dict(
            {**data, "random_maze": {**data["random_maze"], "eval_seed_offset": 5}}
        )


def test_scheduler_promotes_on_recent_success():
    sched = CurriculumScheduler(SMALL)
    for _ in range(4):
        assert not sched.on_episode_end(0, True)  # min_episodes 전
    assert sched.on_episode_end(0, True)
    assert sched.level_index == 1 and sched.episodes_at_level == 0
    assert np.isnan(sched.success_rate)  # 새 레벨은 기록이 비어 있다
    # 3/5 = 0.6 < 0.8이면 올라가지 않는다
    for success in (True, False, False, True, True):
        assert not sched.on_episode_end(1, success)
    assert sched.success_rate == pytest.approx(0.6)
    assert sched.level_index == 1


def test_scheduler_window_uses_recent_episodes_only():
    sched = CurriculumScheduler(SMALL, level_index=1)
    for success in (False, False, False, False, False, True, True, True):
        promoted = sched.on_episode_end(1, success)
    assert not promoted  # 최근 5개 F F T T T = 0.6
    assert sched.on_episode_end(1, True)  # F T T T T = 0.8


def test_scheduler_ignores_other_levels_and_stops_at_last():
    sched = CurriculumScheduler(SMALL, level_index=2)
    assert not sched.on_episode_end(0, True)  # 복습 에피소드는 세지 않는다
    assert sched.episodes_at_level == 0
    for _ in range(20):
        assert not sched.on_episode_end(2, True)
    assert sched.is_last and sched.level_index == 2


def test_scheduler_state_round_trip():
    sched = CurriculumScheduler(SMALL)
    for _ in range(5):
        sched.on_episode_end(0, True)
    sched.on_episode_end(1, False)
    other = CurriculumScheduler(SMALL)
    other.load_state_dict(sched.state_dict())
    assert other.state_dict() == sched.state_dict()
    with pytest.raises(ValueError):
        CurriculumScheduler(
            dataclasses.replace(SMALL, levels=(Level(1),))
        ).load_state_dict(sched.state_dict())


def test_sampler_fixed_and_pulled_start():
    sampler = MazeSampler(CurriculumConfig())
    rng = np.random.default_rng(0)
    pulled = sampler.maze(Level(3, 0.5), rng)
    assert pulled is sampler.maze(Level(3, 0.5), rng)  # 한 번 만들고 다시 쓴다
    real = curriculum_maze(3)
    assert pulled.start_m == start_along_path(real, [0.5])[0] != real.start_m
    assert sampler.maze(Level(3), rng).start_m == real.start_m


def test_sampler_random_maze_seeds_split_train_and_eval():
    config = CurriculumConfig()
    sampler = MazeSampler(config)
    rng = np.random.default_rng(0)
    train_names = {sampler.maze(Level(4), rng).name for _ in range(5)}
    assert len(train_names) == 5
    for name in train_names:
        assert int(name.rsplit("seed", 1)[1]) < config.random_maze.train_seeds
    eval_maze = sampler.maze(Level(4), rng, eval_index=3)
    assert eval_maze.name.endswith(f"seed{config.random_maze.eval_seed_offset + 3}")


def short_single(max_steps=30):
    config = load_env_config(REPO_ROOT / "configs" / "env.yaml")
    config["episode"] = {**config["episode"], "max_steps": max_steps}
    return MazeTiltSingleEnv(env_config=config)


def test_env_api_and_level_in_info():
    env = CurriculumEnv(short_single(), SMALL)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # 래퍼라서 내는 안내 경고
        check_env(env, skip_render_check=True)
    _, info = env.reset(seed=0)
    assert info[LEVEL_KEY] == 0 and info["maze"] == "curriculum_1_empty"
    _, _, _, _, info = env.step(np.zeros(4))
    assert info[LEVEL_KEY] == 0
    env.set_level(2)
    _, info = env.reset()
    assert info[LEVEL_KEY] == 2 and info["maze"] == "real"
    with pytest.raises(ValueError):
        env.set_level(3)


def test_env_review_picks_earlier_levels():
    config = dataclasses.replace(SMALL, review_prob=0.5)
    env = CurriculumEnv(short_single(), config, level_index=2)
    env.reset(seed=0)
    levels = [env.reset()[1][LEVEL_KEY] for _ in range(200)]
    share = np.mean([lv < 2 for lv in levels])
    assert 0.35 < share < 0.65
    assert set(levels) == {0, 1, 2}
    # 평가는 복습하지 않는다
    env = CurriculumEnv(short_single(), config, level_index=2, eval=True)
    assert {env.reset(seed=0)[1][LEVEL_KEY] for _ in range(20)} == {2}


def test_env_eval_uses_same_held_out_mazes():
    config = CurriculumConfig()
    env = CurriculumEnv(short_single(), config, len(config.levels) - 1, eval=True)
    first = [env.reset(seed=7 if i == 0 else None)[1]["maze"] for i in range(3)]
    again = [env.reset(seed=7 if i == 0 else None)[1]["maze"] for i in range(3)]
    offset = config.random_maze.eval_seed_offset
    assert first == again == [f"random_5x5_seed{offset + i}" for i in range(3)]


def test_env_options_maze_overrides():
    env = CurriculumEnv(short_single(), SMALL)
    _, info = env.reset(seed=0, options={"maze": curriculum_maze(2)})
    assert info["maze"] == "curriculum_2_l"


@pytest.mark.parametrize("eval_mode", [False, True])
def test_multi_env_picks_same_levels_and_mazes_as_single_env(eval_mode):
    """PPO와 MAPPO를 비교하려면 같은 seed에서 레벨·미로·출발점 노이즈가 같아야 한다."""
    config = CurriculumConfig(review_prob=0.5)
    last = len(config.levels) - 1
    single = CurriculumEnv(short_single(), config, last, eval=eval_mode)
    multi = CurriculumMultiEnv(MazeTiltMultiEnv(), config, last, eval=eval_mode)
    for i in range(20):
        seed = 3 if i == 0 else None
        obs, info = single.reset(seed=seed)
        multi_obs, infos = multi.reset(seed=seed)
        assert infos["arm_l"][LEVEL_KEY] == info[LEVEL_KEY]
        assert infos["arm_l"]["maze"] == info["maze"]
        np.testing.assert_array_equal(multi_obs["arm_l"], obs)
    multi.close()


PPO_SMALL = PpoConfig(
    total_steps=256,
    n_envs=2,
    n_steps=64,
    epochs=1,
    num_minibatches=2,
    hidden_sizes=(16, 16),
    subproc_env=False,
    eval_every_steps=10_000,
    eval_episodes=1,
    checkpoint_every_steps=10_000,
)


def make_curriculum_trainer(tmp_path, writer, config=PPO_SMALL, resume=False):
    logger = RunLogger("ppo", "c", 0, {}, root=tmp_path, writer=writer, resume=resume)
    last = len(SMALL.levels) - 1
    return PpoTrainer(
        config,
        lambda: CurriculumEnv(short_single(), SMALL),
        logger,
        0,
        eval_env_fn=lambda: CurriculumEnv(short_single(), SMALL, last, eval=True),
        curriculum=CurriculumScheduler(SMALL),
    )


def test_trainer_promotes_and_sets_env_level(tmp_path):
    trainer = make_curriculum_trainer(tmp_path, InMemoryWriter())
    try:
        infos = [{LEVEL_KEY: 0, "is_success": True}] * 2
        for _ in range(3):
            trainer._on_episodes_end(infos, [True, True])
        assert trainer.curriculum.level_index == 1
        assert trainer.vec_env.get_attr("level_index") == [1, 1]
        assert trainer.eval_env.level_index == 2  # 평가는 마지막 레벨 고정
    finally:
        trainer.close()


def test_trainer_saves_and_resumes_curriculum(tmp_path):
    writer = InMemoryWriter()
    trainer = make_curriculum_trainer(tmp_path, writer)
    trainer.curriculum.load_state_dict(
        {"level_index": 1, "recent": [True], "episodes_at_level": 1}
    )
    trainer.vec_env.env_method("set_level", 1)
    trainer.train()
    trainer.close()
    trainer.logger.close()
    assert writer.values(Tags.CURRICULUM_LEVEL)
    meta = load_checkpoint_meta(trainer.checkpoint_dir / LAST_CHECKPOINT)
    assert meta["curriculum"]["level_index"] >= 1

    config = dataclasses.replace(PPO_SMALL, total_steps=384)
    again = make_curriculum_trainer(tmp_path, InMemoryWriter(), config, resume=True)
    try:
        again.load(again.checkpoint_dir / LAST_CHECKPOINT)
        assert again.curriculum.state_dict() == meta["curriculum"]
        level = meta["curriculum"]["level_index"]
        assert again.vec_env.get_attr("level_index") == [level, level]
    finally:
        again.close()


def test_evaluate_through_wrapper_records_time():
    from twintilt.rl.ppo.evaluate import evaluate

    class Toward:  # 출구 쪽으로 기울이는 정책 대신, 출구에서 시작해 바로 성공시킨다
        def predict(self, obs, deterministic=True):
            return np.zeros(4, dtype=np.float32), None

    env = CurriculumEnv(short_single(), SMALL, eval=True)
    maze = curriculum_maze(1)
    maze = dataclasses.replace(maze, start_m=maze.exit_m)
    env.reset = lambda seed=None, options=None, _r=env.reset: _r(
        seed=seed, options={"maze": maze}
    )
    result = evaluate(Toward(), env, episodes=2, seed=0)
    assert result.success_rate == 1.0 and result.mean_time_sec >= 0.0
