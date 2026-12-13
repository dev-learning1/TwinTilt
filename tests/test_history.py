"""학습 실행 기록 읽기(twintilt.rl.history) 시험."""

import numpy as np
import pytest

from twintilt.rl.history import (
    find_runs,
    first_step_reaching,
    load_run,
    load_scalars,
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
