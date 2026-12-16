"""자동 평가 (계획서 기능 19, README 평가 지표). 실행 진입점은 scripts/evaluate.py.

학습한 정책(PPO·MAPPO)을 커리큘럼 단계(1~4)별 미로에서 결정적 행동으로 여러 번 돌려 지표를 잰다.

- 두 방식이 같은 조건으로 평가된다: 같은 seed면 단계마다 같은 출발 위치 노이즈를 쓰고, 4단계는
  같은 평가용 무작위 미로(학습에서 안 본 미로, `MazeSampler`)를 차례로 쓴다.
  4단계 결과는 최종 평가(`twintilt.rl.history.run_final_eval`)와 같다
- 지표: 성공률, 평균 도달 시간, 움직임 부드러움(스텝당 기울기 변화량), 출구 진입 속도
- 학습 중 평가(`twintilt.rl.ppo.evaluate`, `twintilt.rl.mappo.evaluate`)는 best 체크포인트를
  고르는 용도라 평균만 낸다. 여기서는 에피소드마다 기록을 남긴다
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from twintilt.envs import ENV_VERSION
from twintilt.envs.core import InfoKeys
from twintilt.envs.env_multi import AGENTS, MazeTiltMultiEnv
from twintilt.envs.env_single import MazeTiltSingleEnv
from twintilt.envs.randomize import RandomizationConfig
from twintilt.envs.reward import RewardConfig
from twintilt.rl.curriculum import (
    CurriculumConfig,
    CurriculumEnv,
    Level,
    RandomMazeConfig,
)
from twintilt.rl.history import Run
from twintilt.rl.logger import EpisodeStats, Tags
from twintilt.rl.mappo.curriculum_env import CurriculumMultiEnv

STAGES = (1, 2, 3, 4)
EPISODES = 100  # README: 100회
SEED = 20000  # 최종 평가와 같다. 학습 중 평가(10000)와 다르다
# evaluate_run의 randomize 기본값: 그 실행이 학습한 랜덤화 조건(run_config)을 쓴다
RUN_RANDOMIZE = "run"
CHECKPOINT_EXT = {"ppo": ".zip", "mappo": ".pt"}

END_SUCCESS, END_TIMEOUT, END_OFF_BOARD = "success", "timeout", "off_board"


class Predictor(Protocol):
    """PPO: SB3 모델처럼 predict(obs, deterministic=)로 행동을 낸다."""

    def predict(
        self, observation: np.ndarray, deterministic: bool = ...
    ) -> tuple[np.ndarray, Any]: ...


class MultiActor(Protocol):
    """MAPPO: MultiAgentPolicy처럼 act(obs dict, deterministic=)로 에이전트별 행동을 낸다."""

    def act(
        self, obs: dict[str, np.ndarray], deterministic: bool = ...
    ) -> tuple[dict[str, np.ndarray], Any]: ...


@dataclass(frozen=True)
class EpisodeRecord:
    """에피소드 하나의 결과."""

    maze: str
    end: str  # END_SUCCESS, END_TIMEOUT, END_OFF_BOARD
    steps: int
    time_sec: float
    reward: float
    tilt_change_mean_deg: float
    # 출구 원에 밖에서 들어간 순간의 속도들 [m/s], 순서대로 (obs_spec 6절)
    entry_speeds_mps: tuple[float, ...]

    @property
    def success(self) -> bool:
        return self.end == END_SUCCESS


@dataclass(frozen=True)
class StageResult:
    """한 단계에서의 평가 결과."""

    stage: int
    seed: int
    success_max_speed_mps: float | None
    records: tuple[EpisodeRecord, ...]

    def summary(self) -> dict[str, float | int | None]:
        """지표. 해당하는 에피소드가 없는 값은 None.

        - success_rate: 성공 비율
        - mean_time_sec: 성공한 에피소드의 평균 시간 [s]
        - tilt_change_mean_deg: 스텝당 기울기 변화량 [deg]의 에피소드 평균 (움직임 부드러움)
        - first_entry_success_rate: 출구 원에 처음 들어갈 때 바로 성공한 비율
          (나머지 성공은 빠르게 지나간 뒤 다시 들어와 성공한 것)
        - first_entry_speed_median_mps: 출구 원에 처음 들어간 순간 속도의 중앙값
        - success_entry_speed_max_mps: 성공한 진입 속도의 최댓값 (상한 이하여야 한다)
        """
        records = self.records
        successes = [r for r in records if r.success]
        firsts = [r.entry_speeds_mps[0] for r in records if r.entry_speeds_mps]
        cap = self.success_max_speed_mps
        first_ok = [
            r
            for r in successes
            if r.entry_speeds_mps and (cap is None or r.entry_speeds_mps[0] <= cap)
        ]
        return {
            "episodes": len(records),
            "success_rate": len(successes) / len(records),
            "mean_time_sec": _mean([r.time_sec for r in successes]),
            "tilt_change_mean_deg": _mean([r.tilt_change_mean_deg for r in records]),
            "mean_reward": _mean([r.reward for r in records]),
            "timeouts": sum(r.end == END_TIMEOUT for r in records),
            "off_board": sum(r.end == END_OFF_BOARD for r in records),
            "first_entry_success_rate": len(first_ok) / len(records),
            "first_entry_speed_median_mps": (
                float(np.median(firsts)) if firsts else None
            ),
            "success_entry_speed_max_mps": (
                max(r.entry_speeds_mps[-1] for r in successes) if successes else None
            ),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "seed": self.seed,
            "success_max_speed_mps": self.success_max_speed_mps,
            "summary": self.summary(),
            "episodes": [
                {**asdict(r), "entry_speeds_mps": list(r.entry_speeds_mps)}
                for r in self.records
            ],
        }


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


def episode_record(infos: Sequence[Mapping[str, Any]], control_period_sec: float):
    """에피소드의 step info들(reset info 제외) → EpisodeRecord."""
    stats = EpisodeStats()
    entries = []
    for info in infos:
        stats.add(info)
        speed = info[InfoKeys.EXIT_ENTRY_SPEED_MPS]
        if speed is not None:
            entries.append(float(speed))
    last = infos[-1]
    if last[InfoKeys.IS_SUCCESS]:
        end = END_SUCCESS
    elif last[InfoKeys.BALL_OFF_BOARD]:
        end = END_OFF_BOARD
    else:
        end = END_TIMEOUT
    return EpisodeRecord(
        maze=str(last[InfoKeys.MAZE]),
        end=end,
        steps=stats.length,
        time_sec=stats.length * control_period_sec,
        reward=stats.reward_total,
        tilt_change_mean_deg=stats.summary()[Tags.ENV_TILT_CHANGE_MEAN_DEG],
        entry_speeds_mps=tuple(entries),
    )


# ── 단계별 평가 ────────────────────────────────────────────────


def stage_config(stage: int, random_maze: RandomMazeConfig) -> CurriculumConfig:
    """그 단계 하나만 있는 커리큘럼. 평가 모드 LevelPicker가 4단계 평가용 미로를 고른다."""
    return CurriculumConfig(levels=(Level(stage),), random_maze=random_maze)


def evaluate_single(
    model: Predictor,
    stage: int,
    env_config: Mapping[str, Any] | None = None,
    reward_config: RewardConfig | None = None,
    episodes: int = EPISODES,
    seed: int = SEED,
    random_maze: RandomMazeConfig | None = None,
    randomize: RandomizationConfig | Mapping[str, Any] | None = None,
) -> StageResult:
    """단일 정책(PPO)을 그 단계에서 평가한다. randomize가 있으면 도메인 랜덤화를 켠 환경에서 평가한다."""
    env = CurriculumEnv(
        MazeTiltSingleEnv(
            None, _copy(env_config), reward_config, randomize=_plain(randomize)
        ),
        stage_config(stage, random_maze or RandomMazeConfig()),
        eval=True,
    )

    def episode(first_seed: int | None) -> list[dict]:
        obs, _ = env.reset(seed=first_seed)
        infos, done = [], False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            infos.append(info)
            done = terminated or truncated
        return infos

    try:
        return _run(env.unwrapped.core, episode, stage, episodes, seed)
    finally:
        env.close()


def evaluate_multi(
    policy: MultiActor,
    stage: int,
    env_config: Mapping[str, Any] | None = None,
    reward_config: RewardConfig | None = None,
    episodes: int = EPISODES,
    seed: int = SEED,
    random_maze: RandomMazeConfig | None = None,
    randomize: RandomizationConfig | Mapping[str, Any] | None = None,
) -> StageResult:
    """두 에이전트 정책(MAPPO)을 그 단계에서 평가한다. 지표는 첫 에이전트의 info로 잰다
    (판·공 상태와 성공 여부는 두 에이전트가 같다)."""
    env = CurriculumMultiEnv(
        MazeTiltMultiEnv(
            None, _copy(env_config), reward_config, randomize=_plain(randomize)
        ),
        stage_config(stage, random_maze or RandomMazeConfig()),
        eval=True,
    )

    def episode(first_seed: int | None) -> list[dict]:
        obs, _ = env.reset(seed=first_seed)
        infos = []
        while env.agents:
            actions, _ = policy.act(obs, deterministic=True)
            obs, _, _, _, step_infos = env.step(actions)
            infos.append(step_infos[AGENTS[0]])
        return infos

    try:
        return _run(env.core, episode, stage, episodes, seed)
    finally:
        env.close()


def _plain(randomize):
    """Mapping은 dict로 (환경은 dict·설정 객체·경로를 받는다)."""
    return dict(randomize) if isinstance(randomize, Mapping) else randomize


def _copy(env_config: Mapping[str, Any] | None) -> dict[str, Any] | None:
    return None if env_config is None else dict(env_config)


def _run(
    core,
    episode: Callable[[int | None], list[dict]],
    stage: int,
    episodes: int,
    seed: int,
) -> StageResult:
    if stage not in STAGES:
        raise ValueError(f"단계는 {STAGES} 중 하나다: {stage}")
    if episodes <= 0:
        raise ValueError(f"episodes는 양수여야 한다: {episodes}")
    records = tuple(
        episode_record(episode(seed if i == 0 else None), core.control_period_sec)
        for i in range(episodes)
    )
    return StageResult(stage, seed, core.episode_config.success_max_speed_mps, records)


# ── 실행 폴더 평가 ─────────────────────────────────────────────


def checkpoint_path(run: Run, checkpoint: str = "best"):
    """실행 폴더의 체크포인트 파일. checkpoint는 확장자 뺀 이름 (best, last, step_<N>)."""
    from twintilt.rl.ppo.trainer import CHECKPOINT_DIR

    if run.algo not in CHECKPOINT_EXT:
        raise ValueError(f"모르는 algo: {run.algo}")
    return run.path / CHECKPOINT_DIR / f"{checkpoint}{CHECKPOINT_EXT[run.algo]}"


def evaluate_run(
    run: Run,
    stages: Sequence[int] = STAGES,
    episodes: int = EPISODES,
    seed: int = SEED,
    checkpoint: str = "best",
    randomize: RandomizationConfig | Mapping[str, Any] | None | str = RUN_RANDOMIZE,
    onnx: str | Path | None = None,
) -> dict[int, StageResult]:
    """실행 폴더의 체크포인트를 그 실행의 환경·보상 설정으로 단계마다 평가한다.

    randomize: 기본은 그 실행이 학습한 랜덤화 조건(run_config)을 그대로 쓴다. 설정을 주면 그 조건으로,
        None을 주면 끄고 평가한다 (학습 끔/켬 × 평가 끔/켬 비교용).
    onnx: 체크포인트 대신 이 ONNX 정책(scripts/export_onnx.py)을 그 실행의 환경 설정으로 평가한다.
        실제 로봇에 넣을 파일이 시뮬레이션에서 원래 정책처럼 동작하는지 확인하는 용도다.
        PPO·MAPPO 모두 단일 환경으로 평가한다 (같은 seed면 두 환경의 조건이 같다).

    Raises:
        ValueError: 실행의 ENV_VERSION이 지금 코드와 다를 때 (다른 환경 조건의 정책이다).
            ONNX의 ENV_VERSION·알고리즘·랜덤화 설정이 실행과 다를 때.
        FileNotFoundError: 체크포인트(또는 ONNX 파일)가 없을 때.
    """
    if run.env_version != ENV_VERSION:
        raise ValueError(
            f"{run.run_id}: ENV_VERSION이 다릅니다 (실행 {run.env_version}, 지금 {ENV_VERSION})"
        )
    path = checkpoint_path(run, checkpoint) if onnx is None else Path(onnx)
    if not path.exists():
        raise FileNotFoundError(f"체크포인트가 없습니다: {path}")
    env_config = run.config["env"]
    reward_config = RewardConfig(**run.config["reward"])
    if isinstance(randomize, str) and randomize == RUN_RANDOMIZE:
        randomize = run.config.get("randomize")
    curriculum = run.config.get("curriculum")
    random_maze = (
        CurriculumConfig.from_dict(curriculum).random_maze
        if curriculum is not None
        else RandomMazeConfig()
    )
    if onnx is not None:
        from twintilt.rl.export import OnnxPredictor, check_onnx_for_run

        policy, evaluate = OnnxPredictor(path), evaluate_single
        check_onnx_for_run(policy.metadata, run)
    elif run.algo == "ppo":
        from stable_baselines3 import PPO

        policy, evaluate = PPO.load(path, device="cpu"), evaluate_single
    else:
        policy, evaluate = load_mappo_policy(path), evaluate_multi
    return {
        stage: evaluate(
            policy,
            stage,
            env_config,
            reward_config,
            episodes=episodes,
            seed=seed,
            random_maze=random_maze,
            randomize=randomize,
        )
        for stage in stages
    }


def load_mappo_policy(path):
    from twintilt.rl.mappo.policy import MultiAgentPolicy
    from twintilt.rl.mappo.trainer import load_checkpoint

    data = load_checkpoint(path)
    config = data["config"]
    policy = MultiAgentPolicy(
        config["share_actor"], config["hidden_sizes"], config["log_std_init"]
    )
    policy.load_state_dict(data["policy"])
    policy.eval()
    return policy


# ── 시드 묶기 ──────────────────────────────────────────────────


def aggregate(summaries: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """같은 실험의 시드별 summary → 지표마다 {mean, min, max, seeds}.

    README 평가 지표는 시드 평균으로 잰다. 시드 중 하나라도 값이 없으면(None) 평균은 None.
    """
    result = {}
    for key in summaries[0]:
        values = [s[key] for s in summaries]
        known = [v for v in values if v is not None and not _isnan(v)]
        complete = len(known) == len(values)
        result[key] = {
            "mean": float(np.mean(known)) if complete else None,
            "min": float(min(known)) if known else None,
            "max": float(max(known)) if known else None,
            "seeds": values,
        }
    return result


def _isnan(value: Any) -> bool:
    return isinstance(value, float) and math.isnan(value)
