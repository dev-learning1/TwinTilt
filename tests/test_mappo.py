"""MAPPO(twintilt.rl.mappo) 시험."""

import dataclasses

import numpy as np
import pytest
import torch

from twintilt.envs.env_multi import AGENTS, MazeTiltMultiEnv
from twintilt.envs.obs import load_env_config
from twintilt.envs.randomize import load_randomize_config
from twintilt.rl.curriculum import (
    LEVEL_KEY,
    CurriculumConfig,
    CurriculumScheduler,
    Level,
)
from twintilt.rl.logger import InMemoryWriter, RunLogger, Tags
from twintilt.rl.mappo.buffer import compute_gae
from twintilt.rl.mappo.config import MappoConfig, load_mappo_config
from twintilt.rl.mappo.critic_input import make_critic_input
from twintilt.rl.mappo.curriculum_env import CurriculumMultiEnv
from twintilt.rl.mappo.policy import JointActor, MultiAgentPolicy
from twintilt.rl.mappo.trainer import LAST_CHECKPOINT, MappoTrainer, load_checkpoint
from twintilt.rl.mappo.vec_env import SerialVecEnv
from twintilt.sim.maze_model import REPO_ROOT

SMALL = MappoConfig(
    total_steps=256,
    n_envs=2,
    n_steps=64,
    epochs=2,
    num_minibatches=2,
    hidden_sizes=(16, 16),
    eval_every_steps=10_000,
    eval_episodes=1,
    checkpoint_every_steps=10_000,
)


def short_env(max_steps=50):
    """에피소드를 짧게 줄인 벽 없는 판."""
    config = load_env_config(REPO_ROOT / "configs" / "env.yaml")
    config["episode"] = {**config["episode"], "max_steps": max_steps}
    return MazeTiltMultiEnv(env_config=config)


def make_trainer(tmp_path, name, config=SMALL, seed=0, writer=None, resume=False):
    writer = writer or InMemoryWriter()
    logger = RunLogger(
        "mappo", name, seed, {}, root=tmp_path, writer=writer, resume=resume
    )
    return MappoTrainer(config, short_env, logger, seed)


def random_obs(batch):
    return torch.rand(batch, len(AGENTS), 11) * 2 - 1


def test_yaml_matches_defaults():
    assert load_mappo_config(REPO_ROOT / "configs" / "mappo.yaml") == MappoConfig()


def test_config_rejects_missing_and_unknown_keys():
    data = MappoConfig().to_dict()
    with pytest.raises(ValueError):
        MappoConfig.from_dict({**data, "typo": 1})
    with pytest.raises(ValueError):
        MappoConfig.from_dict({k: v for k, v in data.items() if k != "lr"})
    with pytest.raises(ValueError):
        MappoConfig.from_dict({**data, "critic_input": "all"})
    assert MappoConfig.from_dict({**data, "lr": "3e-4"}).lr == 3e-4


@pytest.mark.parametrize("share", [False, True])
def test_policy_shapes(share):
    policy = MultiAgentPolicy(share, hidden_sizes=(8, 8))
    assert len(policy.actors) == (1 if share else 2)
    assert policy.actors[0].mean_net[0].in_features == (13 if share else 11)
    obs = random_obs(5)
    actions, log_probs = policy.sample(obs)
    assert actions.shape == (5, 2, 2) and log_probs.shape == (5, 2)
    again, entropy = policy.evaluate_actions(obs, actions)
    torch.testing.assert_close(again, log_probs)
    assert entropy.shape == (5, 2)
    action_dict, log_prob_dict = policy.act(
        {a: np.zeros(11, np.float32) for a in AGENTS}
    )
    assert set(action_dict) == set(log_prob_dict) == set(AGENTS)
    assert action_dict["arm_l"].shape == (2,)


def test_one_hot_is_appended():
    policy = MultiAgentPolicy(share_actor=True, hidden_sizes=(8, 8))
    obs = torch.zeros(3, 11)
    assert policy.actor_input(obs, 0)[:, 11:].tolist() == [[1.0, 0.0]] * 3
    assert policy.actor_input(obs, 1)[:, 11:].tolist() == [[0.0, 1.0]] * 3


@pytest.mark.parametrize("share", [False, True])
def test_joint_actor_order(share):
    """(arm_l 높이, arm_l 손목, arm_r 높이, arm_r 손목) 순서."""
    torch.manual_seed(0)
    policy = MultiAgentPolicy(share, hidden_sizes=(8, 8))
    for actor in policy.actors:
        torch.nn.init.normal_(actor.mean_net[-1].weight, std=0.5)
    obs = np.random.default_rng(0).uniform(-1, 1, 11).astype(np.float32)
    joint = JointActor(policy)(torch.from_numpy(obs)[None])[0].detach().numpy()
    actions, _ = policy.act({a: obs for a in AGENTS}, deterministic=True)
    expected = np.clip(np.concatenate([actions["arm_l"], actions["arm_r"]]), -1, 1)
    np.testing.assert_allclose(joint, expected, rtol=1e-6)
    assert not np.allclose(joint[:2], joint[2:])


@pytest.mark.parametrize(("name", "dim"), [("state", 15), ("obs", 11)])
def test_critic_inputs(name, dim):
    critic_input = make_critic_input(name)
    obs = np.zeros((4, 2, 11), np.float32)
    state = np.zeros((4, 15), np.float32)
    assert critic_input.dim == dim
    assert critic_input(obs, state).shape == (4, dim)


def test_gae_by_hand():
    column = lambda *v: torch.tensor(v, dtype=torch.float32)[:, None]
    advantages, returns = compute_gae(
        rewards=column(1, 1, 1),
        values=column(0.5, 0.5, 0.5),
        next_values=column(0.5, 0.5, 2.0),
        terminated=column(0, 0, 0),
        done=column(0, 0, 0),
        gamma=0.5,
        gae_lambda=0.5,
    )
    # δ = [0.75, 0.75, 1.5], A = δ + 0.25·A(다음)
    np.testing.assert_allclose(advantages[:, 0], [1.03125, 1.125, 1.5])
    np.testing.assert_allclose(returns[:, 0], [1.53125, 1.625, 2.0])


def test_gae_terminated_and_truncated():
    column = lambda *v: torch.tensor(v, dtype=torch.float32)[:, None]
    common = {
        "rewards": column(1, 1),
        "values": column(0, 0),
        "next_values": column(10, 4),
        "gamma": 0.5,
        "gae_lambda": 1.0,
    }
    # 첫 스텝에서 에피소드가 끝난다. 둘 다 다음 에피소드의 이득은 이어 더하지 않는다
    terminated, _ = compute_gae(terminated=column(1, 0), done=column(1, 0), **common)
    truncated, _ = compute_gae(terminated=column(0, 0), done=column(1, 0), **common)
    assert terminated[:, 0].tolist() == [1.0, 3.0]
    assert truncated[:, 0].tolist() == [6.0, 3.0]  # 1 + 0.5 × 마지막 상태의 V


def test_vec_env_auto_reset_and_final_values():
    env = SerialVecEnv(lambda: short_env(max_steps=3), n_envs=2, base_seed=5)
    obs, state = env.reset()
    assert obs.shape == (2, 2, 11) and state.shape == (2, 15)
    for _ in range(2):
        step = env.step(np.full((2, 2, 2), 5.0))
        np.testing.assert_array_equal(step.obs, step.final_obs)
    step = env.step(np.full((2, 2, 2), 5.0))
    assert step.truncated.all() and not step.terminated.any()
    np.testing.assert_array_equal(step.final_state[:, 11:], 1.0)  # 잘린 행동
    np.testing.assert_array_equal(step.state[:, 11:], 0.0)  # reset한 뒤
    env.close()


def test_same_seed_same_result(tmp_path):
    trainers = [make_trainer(tmp_path, name) for name in ("a", "b")]
    results = [t.train() for t in trainers]
    np.testing.assert_equal(vars(results[0]), vars(results[1]))  # nan끼리도 같음
    for x, y in zip(*(t.policy.state_dict().values() for t in trainers)):
        torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_checkpoint_round_trip_and_resume(tmp_path):
    first = make_trainer(tmp_path, "run")
    first.train()
    first.logger.close()
    path = first.checkpoint_dir / LAST_CHECKPOINT
    assert path.is_file() and (first.checkpoint_dir / "best.pt").is_file()

    config = dataclasses.replace(SMALL, total_steps=384)
    resumed = make_trainer(tmp_path, "run", config=config, resume=True)
    resumed.load(path)
    assert resumed.global_step == first.global_step == 256
    obs = {a: np.full(11, 0.3, np.float32) for a in AGENTS}
    for a in AGENTS:
        np.testing.assert_array_equal(
            resumed.policy.act(obs, deterministic=True)[0][a],
            first.policy.act(obs, deterministic=True)[0][a],
        )
    resumed.train()
    assert resumed.global_step == 384
    assert (resumed.logger.run_dir.path / "config_resume1.yaml").is_file()

    other = dataclasses.replace(SMALL, share_actor=True)
    with pytest.raises(ValueError):
        make_trainer(tmp_path, "other", config=other).load(path)


@pytest.mark.parametrize(
    "options", [{}, {"share_actor": True, "critic_input": "obs", "value_norm": False}]
)
def test_smoke_training_logs_tags(tmp_path, options):
    writer = InMemoryWriter()
    config = dataclasses.replace(SMALL, total_steps=2048, n_steps=128, **options)
    trainer = make_trainer(tmp_path, "smoke", config=config, writer=writer)
    trainer.train()
    for tag in (
        Tags.LOSS_POLICY,
        Tags.LOSS_VALUE,
        Tags.LOSS_ENTROPY,
        Tags.TRAIN_EPISODE_REWARD,
        Tags.TRAIN_SUCCESS_RATE,
        Tags.EVAL_SUCCESS_RATE,
    ):
        values = writer.values(tag)
        assert values and np.isfinite(values).all(), tag
    trainer.close()


# ── 커리큘럼 ──────────────────────────────────────────────────

CURRICULUM = CurriculumConfig(
    levels=(Level(1), Level(2), Level(3, 0.5)),
    promote_success_rate=0.8,
    window_episodes=5,
    min_episodes=5,
    review_prob=0.0,
)


def make_curriculum_trainer(
    tmp_path, name, curriculum=CURRICULUM, config=SMALL, writer=None, resume=False
):
    writer = writer or InMemoryWriter()
    logger = RunLogger(
        "mappo", name, 0, {}, root=tmp_path, writer=writer, resume=resume
    )
    last = len(curriculum.levels) - 1
    return MappoTrainer(
        config,
        lambda: CurriculumMultiEnv(short_env(), curriculum),
        logger,
        0,
        eval_env_fn=lambda: CurriculumMultiEnv(
            short_env(), curriculum, last, eval=True
        ),
        curriculum=CurriculumScheduler(curriculum),
    )


def test_curriculum_trainer_promotes_and_sets_env_level(tmp_path, capsys):
    writer = InMemoryWriter()
    trainer = make_curriculum_trainer(tmp_path, "c", writer=writer)
    info = {LEVEL_KEY: 0, "is_success": True}
    for _ in range(5):
        trainer._on_episode_end(info)
    assert trainer.curriculum.level_index == 1
    assert [env.level_index for env in trainer.vec_env.envs] == [1, 1]
    assert trainer.eval_env.level_index == 2  # 평가는 마지막 레벨 고정
    assert writer.values(Tags.CURRICULUM_LEVEL) == [1]
    _, infos = trainer.vec_env.envs[0].reset()
    assert infos["arm_l"][LEVEL_KEY] == 1
    trainer.close()


def test_curriculum_collect_counts_finished_episodes(tmp_path):
    """학습 루프에서 끝난 에피소드가 환경마다 한 번씩 스케줄러에 들어간다."""
    config = dataclasses.replace(SMALL, total_steps=256, n_steps=128)
    trainer = make_curriculum_trainer(tmp_path, "c", config=config)
    trainer.collect()  # 50스텝에서 잘리므로 환경마다 2번 끝난다
    assert trainer.curriculum.episodes_at_level == 4
    trainer.close()


def test_curriculum_checkpoint_round_trip_and_resume(tmp_path):
    writer = InMemoryWriter()
    first = make_curriculum_trainer(tmp_path, "run", writer=writer)
    first.curriculum.load_state_dict(
        {"level_index": 1, "recent": [True], "episodes_at_level": 1}
    )
    first.vec_env.set_level(1)
    first.train()
    first.close()
    first.logger.close()
    assert writer.values(Tags.CURRICULUM_LEVEL)
    path = first.checkpoint_dir / LAST_CHECKPOINT
    saved = load_checkpoint(path)

    config = dataclasses.replace(SMALL, total_steps=384)
    again = make_curriculum_trainer(tmp_path, "run", config=config, resume=True)
    again.load(path)
    assert again.curriculum.state_dict() == saved["curriculum"]
    level = saved["curriculum"]["level_index"]
    assert [env.level_index for env in again.vec_env.envs] == [level, level]
    # 저장한 난수에서 이어 뽑는다 (load의 reset이 복습 여부를 한 번 뽑는다)
    for env, state in zip(again.vec_env.envs, saved["rng"]["envs"]):
        expected = np.random.default_rng()
        expected.bit_generator.state = state["picker"]
        expected.random()
        assert env.picker.rng.bit_generator.state == expected.bit_generator.state
    again.close()

    with pytest.raises(ValueError, match="커리큘럼"):
        make_trainer(tmp_path, "plain").load(path)


def test_one_level_curriculum_matches_no_curriculum(tmp_path):
    """벽 없는 판 한 레벨짜리 커리큘럼은 커리큘럼 없이 학습한 것과 결과가 같다."""
    one = dataclasses.replace(CURRICULUM, levels=(Level(1),))
    trainers = [
        make_trainer(tmp_path, "plain"),
        make_curriculum_trainer(tmp_path, "one", curriculum=one),
    ]
    results = [t.train() for t in trainers]
    np.testing.assert_equal(vars(results[0]), vars(results[1]))
    for x, y in zip(*(t.policy.state_dict().values() for t in trainers)):
        torch.testing.assert_close(x, y, rtol=0, atol=0)


def test_checkpoint_records_randomize_and_resume_checks_it(tmp_path):
    """체크포인트에 랜덤화 조건을 적고, 이어 학습할 때 다르면 거절한다 (CONVENTIONS 7.4)."""
    cfg = load_randomize_config().to_dict()
    writer = InMemoryWriter()
    logger = RunLogger("mappo", "d", 0, {}, root=tmp_path, writer=writer)
    first = MappoTrainer(SMALL, short_env, logger, 0, randomize=cfg)
    first.train()
    logger.close()
    path = first.checkpoint_dir / LAST_CHECKPOINT
    assert load_checkpoint(path)["randomize"] == cfg

    for other in (None, {**cfg, "step": {"camera_noise_m": 0.001}}):
        logger = RunLogger(
            "mappo", "d", 0, {}, root=tmp_path, writer=writer, resume=True
        )
        second = MappoTrainer(SMALL, short_env, logger, 0, randomize=other)
        with pytest.raises(ValueError, match="랜덤화"):
            second.load(path)
        logger.close()
