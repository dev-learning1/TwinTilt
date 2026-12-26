"""단일 정책 PPO(twintilt.rl.ppo) 시험."""

import dataclasses
import importlib.util
import math
import sys

import pytest
import torch
import yaml
from stable_baselines3 import PPO

from twintilt.envs.core import InfoKeys
from twintilt.envs.env_single import MazeTiltSingleEnv
from twintilt.envs.obs import load_env_config
from twintilt.envs.randomize import load_randomize_config
from twintilt.rl.logger import InMemoryWriter, RunLogger, Tags
from twintilt.rl.mappo.config import MappoConfig
from twintilt.rl.ppo.bounded_ppo import BoundedPPO, action_bound_penalty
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
    assert {
        "total_steps",
        "n_steps",
        "lr",
        "gamma",
        "ent_coef",
        "action_bound_coef",
    } <= shared
    # best 선택 규칙도 같아야 한다
    assert {
        "eval_episodes",
        "prior_stage_eval_episodes",
        "best_min_prior_success",
        "select_seed_offset",
    } <= shared
    assert {k: ppo[k] for k in shared} == {k: mappo[k] for k in shared}


def test_config_rejects_missing_unknown_and_bad_keys():
    data = PpoConfig().to_dict()
    with pytest.raises(ValueError):
        PpoConfig.from_dict({**data, "typo": 1})
    with pytest.raises(ValueError):
        PpoConfig.from_dict({k: v for k, v in data.items() if k != "lr"})
    with pytest.raises(ValueError):
        PpoConfig.from_dict({**data, "num_minibatches": 3})  # 2048 / 3
    with pytest.raises(ValueError):
        PpoConfig.from_dict({**data, "best_min_prior_success": 1.5})
    with pytest.raises(ValueError):
        PpoConfig.from_dict({**data, "prior_stage_eval_episodes": 0})
    with pytest.raises(ValueError):
        PpoConfig.from_dict({**data, "action_bound_coef": -1.0})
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


@pytest.mark.parametrize(("threshold", "qualified"), [(0.0, True), (1.0, False)])
def test_trainer_evaluates_prior_stages_and_gates_best(tmp_path, threshold, qualified):
    """앞 단계도 평가하고, 기준 아래면 best 조건을 못 채운 것으로 기록한다 (MAPPO와 같은 규칙)."""
    config = dataclasses.replace(
        SMALL, prior_stage_eval_episodes=1, best_min_prior_success=threshold
    )
    writer = InMemoryWriter()
    logger = RunLogger("ppo", "prior", 0, {}, root=tmp_path, writer=writer)
    trainer = PpoTrainer(
        config, short_env, logger, 0, prior_eval_env_fns={1: short_env, 2: short_env}
    )
    try:
        result = trainer.run_evaluation()
        assert writer.values(Tags.eval_prior_success_rate(1))
        assert writer.values(Tags.eval_prior_success_rate(2))
        assert result.qualified is qualified
        assert trainer.best is result
        meta = load_checkpoint_meta(trainer.checkpoint_dir / BEST_CHECKPOINT)
        assert meta["best"]["qualified"] is qualified
    finally:
        trainer.close()


def test_trainer_without_prior_stages_keeps_old_behaviour(tmp_path):
    writer = InMemoryWriter()
    trainer = make_trainer(tmp_path, "noprior", writer=writer)
    try:
        result = trainer.run_evaluation()
        assert result.qualified
        assert math.isnan(result.prior_min_success)
        assert not writer.values(Tags.eval_prior_success_rate(1))
    finally:
        trainer.close()


def test_train_script_curriculum_evaluates_prior_stages(tmp_path, monkeypatch):
    """scripts/train_ppo.py를 커리큘럼·랜덤화로 짧게 돌린다.

    1~3단계도 평가해 best에 남기고, best 선택용 4단계 미로는 select_seed_offset부터 고른다.
    """
    config = tmp_path / "ppo.yaml"
    small = dataclasses.replace(SMALL, total_steps=128, prior_stage_eval_episodes=1)
    config.write_text(yaml.safe_dump(small.to_dict()), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(
        "train_ppo", REPO_ROOT / "scripts" / "train_ppo.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    argv = ["train_ppo.py", "--config", str(config), "--root", str(tmp_path)]
    argv += ["--exp-id", "t-dr", "--curriculum", "--randomize"]
    monkeypatch.setattr(sys, "argv", argv)
    first_mazes = []

    class RecordingTrainer(PpoTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            _, info = self.eval_env.reset(seed=0)
            first_mazes.append(info[InfoKeys.MAZE])

    monkeypatch.setattr(script, "PpoTrainer", RecordingTrainer)
    script.main()
    assert [m.endswith(f"seed{small.select_seed_offset}") for m in first_mazes] == [
        True
    ]
    (best,) = tmp_path.glob("ppo/env-v*/t-dr_s0/checkpoints/best.json")
    assert not math.isnan(load_checkpoint_meta(best)["best"]["prior_min_success"])


def _start_at(env, start_m):
    reset = env.reset

    def wrapped(*, seed=None, options=None):
        return reset(seed=seed, options={**(options or {}), "start_m": start_m})

    return wrapped


def test_checkpoint_records_randomize_and_resume_checks_it(tmp_path):
    """체크포인트에 랜덤화 조건을 적고, 이어 학습할 때 다르면 거절한다 (CONVENTIONS 7.4)."""
    cfg = load_randomize_config().to_dict()
    writer = InMemoryWriter()
    logger = RunLogger("ppo", "d", 0, {}, root=tmp_path, writer=writer)
    first = PpoTrainer(SMALL, short_env, logger, 0, randomize=cfg)
    first.train()
    first.close()
    logger.close()
    meta = load_checkpoint_meta(first.checkpoint_dir / LAST_CHECKPOINT)
    assert meta["randomize"] == cfg

    for other in (None, {**cfg, "step": {"camera_noise_m": 0.001}}):
        logger = RunLogger("ppo", "d", 0, {}, root=tmp_path, writer=writer, resume=True)
        second = PpoTrainer(SMALL, short_env, logger, 0, randomize=other)
        try:
            with pytest.raises(ValueError, match="랜덤화"):
                second.load(second.checkpoint_dir / LAST_CHECKPOINT)
        finally:
            second.close()
            logger.close()


def test_action_bound_penalty_counts_only_the_excess():
    mean = torch.tensor([[0.5, -1.0, 2.0, -3.0]])
    assert action_bound_penalty(mean).item() == pytest.approx((1.0 + 4.0) / 4)


def _train_once(tmp_path, name, coef, bias=0.0):
    """같은 시드로 업데이트 한 번을 한 모델. bias로 행동 평균을 옮겨 둔다."""
    config = dataclasses.replace(SMALL, total_steps=128, action_bound_coef=coef)
    trainer = make_trainer(tmp_path, name, config=config)
    trainer.model.policy.action_net.bias.data.fill_(bias)
    try:
        trainer.train()
    finally:
        trainer.close()
    return trainer


def test_bounded_ppo_equals_sb3_when_means_stay_inside(tmp_path, monkeypatch):
    """감점이 0인 구간에서는 SB3의 PPO.train과 파라미터가 비트까지 같다."""
    bounded = _train_once(tmp_path, "bounded", 0.1)
    assert bounded.model.logger.name_to_value["train/action_bound_penalty"] == 0
    monkeypatch.setattr(BoundedPPO, "train", PPO.train)
    plain = _train_once(tmp_path, "plain", 0.1)
    for a, b in zip(
        bounded.model.policy.parameters(), plain.model.policy.parameters(), strict=True
    ):
        assert torch.equal(a, b)


def test_action_bound_coef_pulls_means_inside_and_survives_reload(tmp_path):
    free = _train_once(tmp_path, "free", 0.0, bias=3.0)
    bound = _train_once(tmp_path, "bound", 10.0, bias=3.0)
    assert (
        bound.model.policy.action_net.bias.mean()
        < free.model.policy.action_net.bias.mean()
    )
    path = bound.checkpoint_dir / LAST_CHECKPOINT
    bound.load(path)
    assert bound.model.action_bound_coef == 10.0
    PPO.load(path, device="cpu")  # 평가와 ONNX 변환은 보통의 PPO로 읽는다
