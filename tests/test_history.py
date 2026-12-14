"""학습 실행 기록 읽기(twintilt.rl.history) 시험."""

import dataclasses

import numpy as np
import pytest

from twintilt.envs import ENV_VERSION
from twintilt.rl.history import (
    find_runs,
    first_step_reaching,
    load_final_eval,
    load_run,
    load_scalars,
    run_final_eval,
    summarize,
)
from twintilt.rl.logger import RunLogger, Tags


def write_run(root, exp_id, seed, resume=False):
    config = {
        "algo": "ppo",
        "exp_id": exp_id,
        "seed": seed,
        "stage": 3,
        "env_version": 1,
    }
    with RunLogger("ppo", exp_id, seed, config, root=root, resume=resume) as logger:
        for step, rate in ((100, 0.0), (200, 0.6), (300, 0.95), (400, 1.0)):
            logger.log_scalar(Tags.TRAIN_SUCCESS_RATE, rate, step)
            logger.log_scalar(Tags.TRAIN_EPISODE_LENGTH, 50.0, step)
        logger.log_scalar(Tags.EVAL_SUCCESS_RATE, 0.8, 400)
        logger.log_scalar(Tags.EVAL_MEAN_TIME_SEC, 4.5, 400)


def test_find_runs_sorted(tmp_path):
    write_run(tmp_path, "b", 0)
    write_run(tmp_path, "a", 1)
    write_run(tmp_path, "a", 0)
    runs = find_runs(tmp_path)
    assert [(r.exp_id, r.seed) for r in runs] == [("a", 0), ("a", 1), ("b", 0)]
    assert runs[0].run_id == "ppo/env-v1/a_s0"
    assert runs[0].stage == 3 and runs[0].resumes == 0


def test_summarize(tmp_path):
    write_run(tmp_path, "a", 0)
    run = find_runs(tmp_path)[0]
    summary = summarize(run, load_scalars(run.path))
    assert summary["steps"] == 400
    assert summary["episodes"] == 4
    assert summary["reach"] == {0.5: 200, 0.9: 300, 0.99: 400}
    # TensorBoard는 float32로 저장한다
    assert summary["last_eval_success"] == summary["best_eval_success"]
    assert summary["last_eval_success"] == pytest.approx(0.8)
    assert summary["last_eval_time"] == pytest.approx(4.5)
    assert summary["minutes"] is not None


def test_resumed_run_merges_events_and_drops_time(tmp_path):
    write_run(tmp_path, "a", 0)
    write_run(tmp_path, "a", 0, resume=True)
    run = find_runs(tmp_path)[0]
    scalars = load_scalars(run.path)
    assert run.resumes == 1
    assert len(scalars.get(Tags.TRAIN_SUCCESS_RATE)) == 8
    assert summarize(run, scalars)["minutes"] is None


def test_run_without_ids_uses_folder_names(tmp_path):
    path = tmp_path / "mappo" / "env-v2" / "X-wall_s3"
    path.mkdir(parents=True)
    (path / "config.yaml").write_text("seed: 3\nstage: 1\n")
    run = load_run(path)
    assert (run.algo, run.exp_id, run.env_version) == ("mappo", "X-wall", 2)


def test_same_step_keeps_logged_order(tmp_path):
    with RunLogger("ppo", "a", 0, {}, root=tmp_path) as logger:
        for value in (0.9, 0.2):
            logger.log_scalar(Tags.TRAIN_SUCCESS_RATE, value, 100)
    series = load_scalars(logger.run_dir.path).get(Tags.TRAIN_SUCCESS_RATE)
    assert series[-1, 1] == pytest.approx(0.2)


def test_first_step_reaching():
    series = np.array([[10, 0.2], [20, 0.5], [30, 0.4]])
    assert first_step_reaching(series, 0.5) == 20
    assert first_step_reaching(series, 0.9) is None
    assert first_step_reaching(np.zeros((0, 2)), 0.5) is None


def test_final_eval_of_mappo_curriculum_run(tmp_path):
    torch = pytest.importorskip("torch")
    from twintilt.envs.core import ENV_YAML, REWARD_YAML
    from twintilt.envs.obs import load_env_config
    from twintilt.envs.reward import load_reward_config
    from twintilt.rl.curriculum import CurriculumConfig
    from twintilt.rl.mappo.config import MappoConfig
    from twintilt.rl.mappo.policy import MultiAgentPolicy

    env_config = load_env_config(ENV_YAML)
    env_config["episode"] = {**env_config["episode"], "max_steps": 5}
    mappo = MappoConfig(hidden_sizes=(16, 16))
    curriculum = CurriculumConfig()
    config = {
        "algo": "mappo",
        "exp_id": "c",
        "seed": 0,
        "stage": 4,
        "env_version": ENV_VERSION,
        "mappo": mappo.to_dict(),
        "env": env_config,
        "reward": dataclasses.asdict(load_reward_config(REWARD_YAML)),
        "curriculum": curriculum.to_dict(),
    }
    with RunLogger("mappo", "c", 0, config, root=tmp_path) as logger:
        run_dir = logger.run_dir.path
    policy = MultiAgentPolicy(mappo.share_actor, mappo.hidden_sizes, mappo.log_std_init)
    (run_dir / "checkpoints").mkdir()
    torch.save(
        {
            "env_version": ENV_VERSION,
            "config": mappo.to_dict(),
            "policy": policy.state_dict(),
        },
        run_dir / "checkpoints" / "best.pt",
    )

    run = load_run(run_dir)
    final = run_final_eval(run, episodes=2, seed=0)
    assert final.episodes == 2 and final.checkpoint == "best.pt"
    assert load_final_eval(run) == final
