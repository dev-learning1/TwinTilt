"""자동 평가(twintilt.rl.evaluation) 시험."""

import math

import numpy as np
import pytest

from twintilt.envs import ENV_VERSION
from twintilt.envs.core import InfoKeys
from twintilt.envs.env_multi import AGENTS
from twintilt.envs.obs import load_env_config
from twintilt.envs.randomize import load_randomize_config
from twintilt.envs.reward import RewardTerms
from twintilt.rl.evaluation import (
    END_OFF_BOARD,
    END_SUCCESS,
    END_TIMEOUT,
    EpisodeRecord,
    StageResult,
    aggregate,
    episode_record,
    evaluate_multi,
    evaluate_run,
    evaluate_single,
)
from twintilt.rl.history import Run
from twintilt.sim.maze_model import REPO_ROOT


def short_config(max_steps=20):
    config = load_env_config(REPO_ROOT / "configs" / "env.yaml")
    config["episode"] = {**config["episode"], "max_steps": max_steps}
    return config


class ZeroSingle:
    def predict(self, observation, deterministic=True):
        return np.zeros(4, dtype=np.float32), None


class ZeroMulti:
    def act(self, obs, deterministic=True):
        return {a: np.zeros(2, dtype=np.float32) for a in AGENTS}, None


def info(success=False, off_board=False, entry=None, delta=(0.0, 0.0)):
    return {
        InfoKeys.MAZE: "m",
        InfoKeys.IS_SUCCESS: success,
        InfoKeys.BALL_OFF_BOARD: off_board,
        InfoKeys.EXIT_ENTRY_SPEED_MPS: entry,
        InfoKeys.DELTA_TILT_RAD: delta,
        InfoKeys.REWARD_TERMS: RewardTerms(1.0, -0.5, 0.0, 0.0, 0.0),
    }


def record(end, entries=(), time_sec=1.0):
    return EpisodeRecord("m", end, 20, time_sec, 0.0, 0.5, tuple(entries))


def test_episode_record_end_reason_and_entries():
    step = math.radians(1.0)
    infos = [info(delta=(step, 0.0)), info(entry=0.8), info(entry=0.2, success=True)]
    r = episode_record(infos, 0.05)
    assert r.end == END_SUCCESS and r.success
    assert r.steps == 3 and math.isclose(r.time_sec, 0.15)
    assert r.entry_speeds_mps == (0.8, 0.2)
    assert math.isclose(r.reward, 1.5)
    assert math.isclose(r.tilt_change_mean_deg, 1.0 / 3)
    assert episode_record([info(off_board=True)], 0.05).end == END_OFF_BOARD
    assert episode_record([info()], 0.05).end == END_TIMEOUT


def test_summary_counts_first_entry_and_reentry():
    records = (
        record(END_SUCCESS, [0.2], time_sec=2.0),  # 첫 진입에 성공
        record(
            END_SUCCESS, [0.9, 0.25], time_sec=4.0
        ),  # 빠르게 지나간 뒤 다시 들어와 성공
        record(END_TIMEOUT, [0.7]),
        record(END_TIMEOUT),  # 출구에 못 감
    )
    s = StageResult(3, 0, 0.3, records).summary()
    assert s["success_rate"] == 0.5
    assert s["mean_time_sec"] == 3.0
    assert s["first_entry_success_rate"] == 0.25
    assert s["first_entry_speed_median_mps"] == 0.7
    assert s["success_entry_speed_max_mps"] == 0.25
    assert s["timeouts"] == 2 and s["off_board"] == 0


def test_summary_without_success_has_none():
    s = StageResult(1, 0, 0.3, (record(END_TIMEOUT),)).summary()
    assert s["success_rate"] == 0.0
    assert s["mean_time_sec"] is None
    assert s["first_entry_speed_median_mps"] is None
    assert s["success_entry_speed_max_mps"] is None


def test_aggregate_over_seeds():
    stats = aggregate(
        [
            {"success_rate": 1.0, "mean_time_sec": 2.0},
            {"success_rate": 0.5, "mean_time_sec": None},
        ]
    )
    assert stats["success_rate"] == {
        "mean": 0.75,
        "min": 0.5,
        "max": 1.0,
        "seeds": [1.0, 0.5],
    }
    # 한 시드라도 값이 없으면 평균을 내지 않는다
    assert stats["mean_time_sec"]["mean"] is None
    assert stats["mean_time_sec"]["min"] == 2.0


@pytest.mark.parametrize("stage", [1, 4])
def test_ppo_and_mappo_get_same_conditions(stage):
    """같은 seed면 PPO와 MAPPO가 같은 미로·같은 출발 위치로 평가된다 (행동이 같으면 결과도 같다)."""
    config = short_config()
    single = evaluate_single(ZeroSingle(), stage, config, episodes=3, seed=7)
    multi = evaluate_multi(ZeroMulti(), stage, config, episodes=3, seed=7)
    assert single.records == multi.records
    assert all(r.end == END_TIMEOUT and r.steps == 20 for r in single.records)
    if stage == 4:  # 에피소드마다 다른 안 본 미로
        assert len({r.maze for r in single.records}) == 3
    again = evaluate_single(ZeroSingle(), stage, config, episodes=3, seed=7)
    assert again.records == single.records


def test_evaluate_run_refuses_other_env_version(tmp_path):
    run = Run(
        path=tmp_path,
        algo="ppo",
        exp_id="x",
        seed=0,
        stage=None,
        env_version=ENV_VERSION - 1,
        config={},
        git_rev="",
        resumes=0,
    )
    with pytest.raises(ValueError, match="ENV_VERSION"):
        evaluate_run(run)


def test_ppo_and_mappo_get_same_randomization():
    """랜덤화를 켜도 같은 seed면 PPO와 MAPPO가 같은 조건으로 평가된다."""
    config = short_config()
    randomize = load_randomize_config()
    kwargs = {"episodes": 3, "seed": 7, "randomize": randomize}
    single = evaluate_single(ZeroSingle(), 3, config, **kwargs)
    multi = evaluate_multi(ZeroMulti(), 3, config, **kwargs)
    assert single.records == multi.records
    # dict(run_config에 저장한 형식)로 줘도 같다
    saved = evaluate_single(
        ZeroSingle(), 3, config, **{**kwargs, "randomize": randomize.to_dict()}
    )
    assert saved.records == single.records


def test_run_condition_groups_by_env_version_and_randomize(tmp_path):
    def run(config, version=2):
        return Run(tmp_path, "ppo", "x", 0, None, version, config, "", 0)

    off = run({})
    on = run({"randomize": load_randomize_config().to_dict()})
    assert (off.randomized, on.randomized) == (False, True)
    assert off.condition == (2, False) and on.condition == (2, True)
    assert off.condition != on.condition != run({}, version=3).condition


# ── 기존 체크포인트 재현 (E-02) ────────────────────────────────────

E02_RUN = REPO_ROOT / "runs" / "mappo" / "env-v2" / "mappo-curriculum-dr_s2"


@pytest.mark.skipif(
    not (E02_RUN / "checkpoints" / "best.pt").exists(),
    reason="runs/에 E-02 실행이 없다",
)
def test_e02_checkpoint_reproduces_after_best_selection_change():
    """best 선택을 바꿔도(앞 단계 조건, 선택용 미로 분리) 이미 학습한 체크포인트의 보고용 평가는 그대로다.

    E-02(docs/experiments/E-02_domain_randomization.md)의 랜덤화 켠 MAPPO 시드 2, 4단계 100회는 96%였다.
    이전 체크포인트의 best 기록도 새 EvalResult로 읽혀야 이어 학습할 수 있다.
    """
    from twintilt.rl.history import load_run
    from twintilt.rl.mappo.evaluate import EvalResult
    from twintilt.rl.mappo.trainer import load_checkpoint

    run = load_run(str(E02_RUN))
    result = evaluate_run(run, stages=[4], episodes=100, checkpoint="best")[4]
    assert result.summary()["success_rate"] == pytest.approx(0.96)
    best = load_checkpoint(E02_RUN / "checkpoints" / "best.pt")["best"]
    assert EvalResult(**best).qualified
