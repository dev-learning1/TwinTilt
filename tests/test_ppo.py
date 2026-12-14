"""단일 정책 PPO(twintilt.rl.ppo) 시험."""

import dataclasses
import math

import pytest

from twintilt.envs.env_single import MazeTiltSingleEnv
from twintilt.envs.obs import load_env_config
from twintilt.rl.logger import InMemoryWriter, RunLogger, Tags
from twintilt.rl.mappo.config import MappoConfig
from twintilt.rl.ppo.config import PpoConfig, load_ppo_config
from twintilt.rl.ppo.evaluate import evaluate
from twintilt.rl.ppo.trainer import (
    BEST_CHECKPOINT,
    LAST_CHECKPOINT,
    PpoTrainer,
    load_checkpoint_meta,
)
from twintilt.sim.maze_model import REPO_ROOT

SMALL = PpoConfig(
    total_steps=256,
    n_envs=2,
    n_steps=64,
    epochs=2,
    num_minibatches=2,
    hidden_sizes=(16, 16),
    subproc_env=False,
    eval_every_steps=10_000,
    eval_episodes=1,
    checkpoint_every_steps=128,
)


def short_env(max_steps=50):
    """에피소드를 짧게 줄인 벽 없는 판."""
    config = load_env_config(REPO_ROOT / "configs" / "env.yaml")
    config["episode"] = {**config["episode"], "max_steps": max_steps}
    return MazeTiltSingleEnv(env_config=config)


def make_trainer(tmp_path, name, config=SMALL, seed=0, writer=None, resume=False):
    writer = writer or InMemoryWriter()
    logger = RunLogger(
        "ppo", name, seed, {}, root=tmp_path, writer=writer, resume=resume
    )
    return PpoTrainer(config, short_env, logger, seed)


def test_yaml_matches_defaults():
    assert load_ppo_config(REPO_ROOT / "configs" / "ppo.yaml") == PpoConfig()


def test_shared_hyperparameters_match_mappo():
    """비교 실험 조건: MAPPO와 겹치는 하이퍼파라미터는 같은 값이다."""
    ppo = load_ppo_config(REPO_ROOT / "configs" / "ppo.yaml").to_dict()
    mappo = MappoConfig().to_dict()
    shared = set(ppo) & set(mappo)
    assert {"total_steps", "n_steps", "lr", "gamma"} <= shared
    assert {k: ppo[k] for k in shared} == {k: mappo[k] for k in shared}


def test_config_rejects_missing_unknown_and_bad_keys():
    data = PpoConfig().to_dict()
    with pytest.raises(ValueError):
        PpoConfig.from_dict({**data, "typo": 1})
    with pytest.raises(ValueError):
        PpoConfig.from_dict({k: v for k, v in data.items() if k != "lr"})
    with pytest.raises(ValueError):
        PpoConfig.from_dict({**data, "num_minibatches": 3})  # 2048 / 3
    assert PpoConfig.from_dict({**data, "lr": "3e-4"}).lr == 3e-4
    assert PpoConfig().batch_size == 512


def test_train_logs_and_saves(tmp_path):
    writer = InMemoryWriter()
    trainer = make_trainer(tmp_path, "t", writer=writer)
    try:
        result = trainer.train()
    finally:
        trainer.close()
    assert trainer.global_step >= SMALL.total_steps
    # 에피소드 태그(RunLoggerCallback), 손실, 평가가 모두 기록된다
    assert writer.values(Tags.TRAIN_EPISODE_REWARD)
    assert len(writer.values(Tags.LOSS_POLICY)) == 2  # 128 스텝마다 업데이트, 256 스텝
    assert all(v >= 0 for v in writer.values(Tags.LOSS_ENTROPY))
    assert writer.values(Tags.EVAL_SUCCESS_RATE) == [result.success_rate]
    ckpt = trainer.checkpoint_dir
    for name in (LAST_CHECKPOINT, BEST_CHECKPOINT, "step_128.zip", "step_256.zip"):
        assert (ckpt / name).is_file()
    meta = load_checkpoint_meta(ckpt / LAST_CHECKPOINT)
    assert meta["global_step"] == trainer.global_step
    assert meta["best"]["episodes"] == 1


def test_resume_continues_steps(tmp_path):
    first = make_trainer(tmp_path, "r")
    first.train()
    first.close()
    first.logger.close()

    config = dataclasses.replace(SMALL, total_steps=384)
    second = make_trainer(tmp_path, "r", config=config, resume=True)
    try:
        second.load(second.checkpoint_dir / LAST_CHECKPOINT)
        assert second.global_step == 256
        assert second.best is not None
        second.train()
        assert second.global_step == 384
    finally:
        second.close()


def test_resume_rejects_changed_hyperparameters(tmp_path):
    first = make_trainer(tmp_path, "c")
    first.train()
    first.close()
    first.logger.close()

    config = dataclasses.replace(SMALL, lr=1e-3)
    second = make_trainer(tmp_path, "c", config=config, resume=True)
    try:
        with pytest.raises(ValueError, match="lr"):
            second.load(second.checkpoint_dir / LAST_CHECKPOINT)
    finally:
        second.close()


def test_evaluate_counts_success_from_exit():
    """출구에서 시작하면 첫 스텝에 성공한다."""

    class Zero:
        def predict(self, observation, deterministic=True):
            return observation[:4] * 0, None

    env = short_env()
    exit_m = env.core.maze.exit_m
    env.reset = _start_at(env, exit_m)
    result = evaluate(Zero(), env, episodes=2, seed=0)
    assert result.success_rate == 1.0
    assert math.isclose(result.mean_time_sec, env.core.control_period_sec)


def _start_at(env, start_m):
    reset = env.reset

    def wrapped(*, seed=None, options=None):
        return reset(seed=seed, options={**(options or {}), "start_m": start_m})

    return wrapped
