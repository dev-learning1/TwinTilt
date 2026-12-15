"""학습 실행 기록(runs/) 읽기. 실행 히스토리 엑셀(scripts/update_run_history.py)과
학습 곡선 그래프(scripts/plot_runs.py)가 함께 쓴다.

실행 폴더 하나(`runs/<algo>/env-v<N>/<exp_id>_s<seed>/`)에서 읽는 것:
- config.yaml (+ 이어서 학습한 config_resume<N>.yaml), git_rev.txt
- TensorBoard 기록 (태그는 twintilt.rl.logger.Tags)
- final_eval.json: 최종 평가 결과 캐시. 없으면 `run_final_eval`로 만든다
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from twintilt.rl.logger import CONFIG_FILE, GIT_REV_FILE, Tags

FINAL_EVAL_FILE = "final_eval.json"
SUCCESS_THRESHOLDS = (0.5, 0.9, 0.99)


@dataclass
class Scalars:
    """태그 → (N, 2) 배열 [step, value], 그리고 기록 시작·끝 시각."""

    series: dict[str, np.ndarray]
    start_time: datetime | None
    end_time: datetime | None

    def get(self, tag: str) -> np.ndarray:
        return self.series.get(tag, np.zeros((0, 2)))


@dataclass
class FinalEval:
    """best 체크포인트의 결정적 평가 (README 평가 지표)."""

    checkpoint: str
    episodes: int
    seed: int
    success_rate: float
    mean_time_sec: float | None
    mean_reward: float
    tilt_change_mean_deg: float


@dataclass
class Run:
    path: Path
    algo: str
    exp_id: str
    seed: int
    stage: int | None
    env_version: int
    config: dict[str, Any]
    git_rev: str
    resumes: int

    @property
    def run_id(self) -> str:
        """runs/ 아래 상대 경로. 엑셀에서 실행을 가리키는 키."""
        return f"{self.algo}/env-v{self.env_version}/{self.path.name}"

    @property
    def randomize(self) -> dict[str, Any] | None:
        """학습한 도메인 랜덤화 설정 (run_config의 randomize). 끈 실행은 None."""
        return self.config.get("randomize")

    @property
    def randomized(self) -> bool:
        return self.randomize is not None

    @property
    def condition(self) -> tuple[int, bool]:
        """비교할 수 있는 실행끼리 같은 값: (ENV_VERSION, 랜덤화 켬/끔). CONVENTIONS 7.4절."""
        return (self.env_version, self.randomized)

    @property
    def algo_config(self) -> dict[str, Any]:
        return self.config.get(self.algo, {})


def find_runs(root: str | Path) -> list[Run]:
    """root(runs/) 아래의 실행 폴더를 (algo, env, exp_id, seed) 순으로 찾는다."""
    runs = [load_run(p.parent) for p in Path(root).glob(f"*/env-v*/*/{CONFIG_FILE}")]
    return sorted(runs, key=lambda r: (r.algo, r.env_version, r.exp_id, r.seed))


def load_run(path: str | Path) -> Run:
    path = Path(path)
    config = yaml.safe_load((path / CONFIG_FILE).read_text(encoding="utf-8"))
    # 실험 스크립트의 config.yaml에는 algo·exp_id·env_version이 없다. 그때는 폴더 규칙
    # <algo>/env-v<N>/<exp_id>_s<seed>에서 읽는다 (CONVENTIONS.md 7.5절)
    rev_file = path / GIT_REV_FILE
    return Run(
        path=path,
        algo=str(config.get("algo") or path.parent.parent.name),
        exp_id=str(config.get("exp_id") or path.name.rsplit("_s", 1)[0]),
        seed=int(config["seed"]),
        stage=config.get("stage"),
        env_version=int(
            config.get("env_version") or path.parent.name.removeprefix("env-v")
        ),
        config=config,
        git_rev=rev_file.read_text(encoding="utf-8").strip()
        if rev_file.exists()
        else "",
        resumes=len(list(path.glob("config_resume*.yaml"))),
    )


def load_scalars(path: str | Path) -> Scalars:
    """실행 폴더의 모든 TensorBoard 파일(이어서 학습한 것 포함)을 합쳐 읽는다."""
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
    )
    from tensorboard.util import tensor_util

    series: dict[str, list[tuple[float, float]]] = {}
    times: list[float] = []
    for file in sorted(Path(path).glob("events.out.tfevents.*")):
        acc = EventAccumulator(str(file), size_guidance={"tensors": 0})
        acc.Reload()
        for tag in acc.Tags()["tensors"]:
            for event in acc.Tensors(tag):
                value = float(tensor_util.make_ndarray(event.tensor_proto))
                series.setdefault(tag, []).append((event.step, value))
                times.append(event.wall_time)
    return Scalars(
        # step만으로 정렬한다. 병렬 환경은 같은 step에 여러 에피소드가 끝나므로 기록 순서를 지켜야
        # "마지막 값"이 맞다
        {
            tag: np.array(sorted(points, key=lambda point: point[0]))
            for tag, points in series.items()
        },
        datetime.fromtimestamp(min(times)) if times else None,
        datetime.fromtimestamp(max(times)) if times else None,
    )


def first_step_reaching(series: np.ndarray, threshold: float) -> int | None:
    """값이 처음 threshold 이상이 된 step. 없으면 None."""
    hits = np.nonzero(series[:, 1] >= threshold)[0] if len(series) else []
    return int(series[hits[0], 0]) if len(hits) else None


# ── 최종 평가 ──────────────────────────────────────────────────


def load_final_eval(run: Run) -> FinalEval | None:
    file = run.path / FINAL_EVAL_FILE
    if not file.exists():
        return None
    return FinalEval(**json.loads(file.read_text(encoding="utf-8")))


def run_final_eval(run: Run, episodes: int, seed: int) -> FinalEval | None:
    """best 체크포인트를 그 실행의 환경·보상 설정으로 평가하고 final_eval.json에 저장한다.

    체크포인트가 없으면 None. 같은 seed면 같은 출발 위치들로 평가한다.
    커리큘럼으로 학습한 실행은 마지막 레벨로 평가한다 (4단계면 학습에서 안 본 무작위 미로들).
    """
    from twintilt.envs.reward import RewardConfig
    from twintilt.sim.maze_gen import curriculum_maze

    curriculum = run.config.get("curriculum")
    env_config = run.config["env"]
    reward_config = RewardConfig(**run.config["reward"])
    if curriculum is not None:
        evaluators = {"ppo": _eval_ppo, "mappo": _eval_mappo}
        if run.algo not in evaluators:
            raise ValueError(f"모르는 algo: {run.algo}")
        result, checkpoint = evaluators[run.algo](
            run, None, env_config, reward_config, episodes, seed, curriculum
        )  # 랜덤화는 _eval_*가 run_config에서 읽는다
    elif run.algo == "ppo":
        result, checkpoint = _eval_ppo(
            run, curriculum_maze(run.stage), env_config, reward_config, episodes, seed
        )
    elif run.algo == "mappo":
        maze = curriculum_maze(run.stage)
        result, checkpoint = _eval_mappo(
            run, maze, env_config, reward_config, episodes, seed
        )
    else:
        raise ValueError(f"모르는 algo: {run.algo}")
    if result is None:
        return None
    final = FinalEval(
        checkpoint=checkpoint,
        episodes=episodes,
        seed=seed,
        success_rate=result.success_rate,
        mean_time_sec=None if np.isnan(result.mean_time_sec) else result.mean_time_sec,
        mean_reward=result.mean_reward,
        tilt_change_mean_deg=result.tilt_change_mean_deg,
    )
    (run.path / FINAL_EVAL_FILE).write_text(
        json.dumps(asdict(final), indent=2), encoding="utf-8"
    )
    return final


def _eval_ppo(run, maze, env_config, reward_config, episodes, seed, curriculum=None):
    from stable_baselines3 import PPO

    from twintilt.envs.env_single import MazeTiltSingleEnv
    from twintilt.rl.ppo.evaluate import evaluate
    from twintilt.rl.ppo.trainer import BEST_CHECKPOINT, CHECKPOINT_DIR

    path = run.path / CHECKPOINT_DIR / BEST_CHECKPOINT
    if not path.exists():
        return None, ""
    model = PPO.load(path, device="cpu")
    env = MazeTiltSingleEnv(
        maze, env_config, reward_config, randomize=run.config.get("randomize")
    )
    if curriculum is not None:
        from twintilt.rl.curriculum import CurriculumConfig, CurriculumEnv

        config = CurriculumConfig.from_dict(curriculum)
        env = CurriculumEnv(env, config, len(config.levels) - 1, eval=True)
    try:
        return evaluate(model, env, episodes, seed), BEST_CHECKPOINT
    finally:
        env.close()


def _eval_mappo(run, maze, env_config, reward_config, episodes, seed, curriculum=None):
    from twintilt.envs.env_multi import MazeTiltMultiEnv
    from twintilt.rl.mappo.evaluate import evaluate
    from twintilt.rl.mappo.policy import MultiAgentPolicy
    from twintilt.rl.mappo.trainer import (
        BEST_CHECKPOINT,
        CHECKPOINT_DIR,
        load_checkpoint,
    )

    path = run.path / CHECKPOINT_DIR / BEST_CHECKPOINT
    if not path.exists():
        return None, ""
    data = load_checkpoint(path)
    config = data["config"]
    policy = MultiAgentPolicy(
        config["share_actor"], config["hidden_sizes"], config["log_std_init"]
    )
    policy.load_state_dict(data["policy"])
    policy.eval()
    env = MazeTiltMultiEnv(
        maze, env_config, reward_config, randomize=run.config.get("randomize")
    )
    if curriculum is not None:
        from twintilt.rl.curriculum import CurriculumConfig
        from twintilt.rl.mappo.curriculum_env import CurriculumMultiEnv

        config = CurriculumConfig.from_dict(curriculum)
        env = CurriculumMultiEnv(env, config, len(config.levels) - 1, eval=True)
    try:
        return evaluate(policy, env, episodes, seed), BEST_CHECKPOINT
    finally:
        env.close()


# ── 요약 ──────────────────────────────────────────────────────


def summarize(run: Run, scalars: Scalars) -> dict[str, Any]:
    """엑셀 한 행에 쓸 학습 기록 요약."""
    success = scalars.get(Tags.TRAIN_SUCCESS_RATE)
    evals = scalars.get(Tags.EVAL_SUCCESS_RATE)
    eval_time = scalars.get(Tags.EVAL_MEAN_TIME_SEC)
    lengths = scalars.get(Tags.TRAIN_EPISODE_LENGTH)
    steps = [s[-1, 0] for s in scalars.series.values() if len(s)]
    minutes = None
    if scalars.start_time and scalars.end_time and run.resumes == 0:
        # 이어서 학습한 실행은 쉬는 시간이 섞이므로 비워 둔다
        minutes = (scalars.end_time - scalars.start_time).total_seconds() / 60
    return {
        "start_time": scalars.start_time,
        "steps": int(max(steps)) if steps else 0,
        "minutes": minutes,
        "episodes": len(lengths),
        "reach": {t: first_step_reaching(success, t) for t in SUCCESS_THRESHOLDS},
        "last_train_success": float(success[-1, 1]) if len(success) else None,
        "best_eval_success": float(evals[:, 1].max()) if len(evals) else None,
        "last_eval_success": float(evals[-1, 1]) if len(evals) else None,
        "last_eval_time": float(eval_time[-1, 1]) if len(eval_time) else None,
    }
