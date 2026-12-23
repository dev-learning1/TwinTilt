"""커리큘럼 스케줄러 (CONVENTIONS 기능 10, obs_spec 2·6절).

레벨은 (단계, 출발점 비율 f)를 차례로 늘어놓은 목록이다 (configs/curriculum.yaml).
예: 1단계 → 2단계 → 3단계 f=0.3 → 0.6 → 1.0 → 4단계(무작위 미로).

- `CurriculumScheduler`: 학습 프로세스에서 끝난 에피소드의 성공 여부를 레벨별로 세고,
  지금 레벨의 최근 성공률이 기준을 넘으면 다음 레벨로 올린다. 알고리즘(PPO·MAPPO)을 모른다
- `MazeSampler`: 레벨에 맞는 미로를 만든다. 4단계는 에피소드마다 새 무작위 미로를 고른다.
  학습용 미로 seed와 평가용 미로 seed를 나눠, 평가는 학습에서 본 적 없는 미로로 한다
- `LevelPicker`: 환경 하나의 reset마다 레벨(복습 포함)과 미로를 고른다
- `CurriculumEnv`: Gymnasium 래퍼. reset마다 레벨에 맞는 미로를 골라 환경에 넘기고,
  step info에 그 에피소드의 레벨 번호(`LEVEL_KEY`)를 남긴다. 병렬 환경에서는
  `vec_env.env_method("set_level", i)`로 레벨을 바꾼다

MAPPO(PettingZoo)는 `twintilt.rl.mappo.curriculum_env.CurriculumMultiEnv`가 `LevelPicker`로
고른 미로를 reset options의 "maze"로 넘긴다.
"""

from __future__ import annotations

import dataclasses
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import yaml

from twintilt.envs.core import InfoKeys
from twintilt.sim.maze_gen import STAGES, curriculum_maze, start_along_path
from twintilt.sim.maze_model import REPO_ROOT, Maze

CURRICULUM_YAML = REPO_ROOT / "configs" / "curriculum.yaml"
LEVEL_KEY = "curriculum_level"  # step info에 남기는 그 에피소드의 레벨 번호


@dataclass(frozen=True)
class Level:
    """커리큘럼 한 칸. start_fraction < 1이면 출발점을 출구 쪽으로 당긴다 (obs_spec 6절)."""

    stage: int
    start_fraction: float = 1.0

    def __post_init__(self) -> None:
        if self.stage not in STAGES:
            raise ValueError(f"단계는 {STAGES[0]}~{STAGES[-1]}이다: {self.stage}")
        if not 0.0 < self.start_fraction <= 1.0:
            raise ValueError(
                f"start_fraction은 0 < f ≤ 1이어야 한다: {self.start_fraction}"
            )

    @property
    def label(self) -> str:
        if self.start_fraction == 1.0:
            return f"{self.stage}단계"
        return f"{self.stage}단계 f={self.start_fraction:g}"


@dataclass(frozen=True)
class RandomMazeConfig:
    """4단계 무작위 미로. 학습은 seed 0 ~ train_seeds-1, 평가는 eval_seed_offset + i."""

    grid: tuple[int, int] = (5, 5)
    train_seeds: int = 10_000
    eval_seed_offset: int = 1_000_000

    def __post_init__(self) -> None:
        if self.train_seeds <= 0 or self.eval_seed_offset < self.train_seeds:
            raise ValueError(f"평가 미로 seed가 학습 미로 seed와 겹친다: {self}")


@dataclass(frozen=True)
class CurriculumConfig:
    """configs/curriculum.yaml. 코드 기본값과 yaml을 같게 둔다 (CONVENTIONS 9.3절)."""

    levels: tuple[Level, ...] = (
        Level(1),
        Level(2),
        Level(3, 0.3),
        Level(3, 0.6),
        Level(3),
        Level(4),
    )
    promote_success_rate: float = 0.9
    window_episodes: int = 100
    min_episodes: int = 200
    review_prob: float = 0.1
    random_maze: RandomMazeConfig = field(default_factory=RandomMazeConfig)

    def __post_init__(self) -> None:
        if not self.levels:
            raise ValueError("레벨이 하나도 없다")
        if not 0.0 < self.promote_success_rate <= 1.0:
            raise ValueError(
                f"promote_success_rate는 (0, 1]: {self.promote_success_rate}"
            )
        if self.window_episodes <= 0 or self.min_episodes < self.window_episodes:
            raise ValueError("min_episodes는 window_episodes 이상이어야 한다")
        if not 0.0 <= self.review_prob < 1.0:
            raise ValueError(f"review_prob는 [0, 1): {self.review_prob}")

    @property
    def target(self) -> Level:
        """마지막 레벨. 학습 중 평가와 최종 평가는 이 레벨로 한다."""
        return self.levels[-1]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CurriculumConfig:
        keys = {f.name for f in dataclasses.fields(cls)}
        if set(data) != keys:
            raise ValueError(
                f"설정 키가 다릅니다. 빠진 키: {sorted(keys - set(data))}, "
                f"모르는 키: {sorted(set(data) - keys)}"
            )
        levels = []
        for raw in data["levels"]:
            unknown = set(raw) - {"stage", "start_fraction"}
            if unknown:
                raise ValueError(f"레벨에 모르는 키: {sorted(unknown)}")
            levels.append(
                Level(int(raw["stage"]), float(raw.get("start_fraction", 1.0)))
            )
        rm = data["random_maze"]
        unknown = set(rm) - {f.name for f in dataclasses.fields(RandomMazeConfig)}
        if unknown:
            raise ValueError(f"random_maze에 모르는 키: {sorted(unknown)}")
        random_maze = RandomMazeConfig(
            grid=tuple(int(v) for v in rm["grid"]),
            train_seeds=int(rm["train_seeds"]),
            eval_seed_offset=int(rm["eval_seed_offset"]),
        )
        return cls(
            levels=tuple(levels),
            promote_success_rate=float(data["promote_success_rate"]),
            window_episodes=int(data["window_episodes"]),
            min_episodes=int(data["min_episodes"]),
            review_prob=float(data["review_prob"]),
            random_maze=random_maze,
        )

    def to_dict(self) -> dict[str, Any]:
        """yaml·체크포인트에 쓸 수 있는 dict (from_dict와 짝)."""
        return {
            "levels": [
                {"stage": lv.stage}
                if lv.start_fraction == 1.0
                else {"stage": lv.stage, "start_fraction": lv.start_fraction}
                for lv in self.levels
            ],
            "promote_success_rate": self.promote_success_rate,
            "window_episodes": self.window_episodes,
            "min_episodes": self.min_episodes,
            "review_prob": self.review_prob,
            "random_maze": {
                "grid": list(self.random_maze.grid),
                "train_seeds": self.random_maze.train_seeds,
                "eval_seed_offset": self.random_maze.eval_seed_offset,
            },
        }


def load_curriculum_config(path: str | Path = CURRICULUM_YAML) -> CurriculumConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: 설정 표가 아닙니다")  # noqa: TRY004 (설정 오류)
    return CurriculumConfig.from_dict(data)


# ── 스케줄러 ──────────────────────────────────────────────────


class CurriculumScheduler:
    """레벨별 최근 성공률로 다음 레벨로 올릴지 정한다. 한 번 올라가면 내려가지 않는다.

    지금 레벨에서 끝난 에피소드만 승급 판단에 쓴다 (복습으로 이전 레벨을 한 에피소드는 세지 않는다).
    """

    def __init__(self, config: CurriculumConfig, level_index: int = 0) -> None:
        if not 0 <= level_index < len(config.levels):
            raise ValueError(f"레벨 번호가 범위 밖이다: {level_index}")
        self.config = config
        self.level_index = level_index
        self._recent: deque[bool] = deque(maxlen=config.window_episodes)
        self._episodes_at_level = 0

    @property
    def level(self) -> Level:
        return self.config.levels[self.level_index]

    @property
    def is_last(self) -> bool:
        return self.level_index == len(self.config.levels) - 1

    @property
    def success_rate(self) -> float:
        """지금 레벨의 최근 window_episodes 에피소드 성공률. 끝난 에피소드가 없으면 nan."""
        return float(np.mean(self._recent)) if self._recent else float("nan")

    @property
    def episodes_at_level(self) -> int:
        return self._episodes_at_level

    def on_episode_end(self, level_index: int, success: bool) -> bool:
        """에피소드 하나의 결과를 더한다. 이번에 다음 레벨로 올라갔으면 True."""
        if level_index != self.level_index:
            return False
        self._recent.append(bool(success))
        self._episodes_at_level += 1
        if self.is_last or self._episodes_at_level < self.config.min_episodes:
            return False
        if self.success_rate < self.config.promote_success_rate:
            return False
        self.level_index += 1
        self._recent.clear()
        self._episodes_at_level = 0
        return True

    def state_dict(self) -> dict[str, Any]:
        """이어서 학습할 때 쓰는 상태. json에 쓸 수 있다."""
        return {
            "level_index": self.level_index,
            "recent": [bool(v) for v in self._recent],
            "episodes_at_level": self._episodes_at_level,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        index = int(state["level_index"])
        if not 0 <= index < len(self.config.levels):
            raise ValueError(f"저장된 레벨 번호가 지금 설정의 범위 밖이다: {index}")
        self.level_index = index
        self._recent = deque(
            (bool(v) for v in state["recent"]), maxlen=self.config.window_episodes
        )
        self._episodes_at_level = int(state["episodes_at_level"])


# ── 미로 고르기 ────────────────────────────────────────────────


class MazeSampler:
    """레벨에 맞는 미로. 1~3단계 미로는 레벨마다 한 번 만들어 두고 다시 쓴다."""

    def __init__(self, config: CurriculumConfig) -> None:
        self.config = config
        self._fixed: dict[Level, Maze] = {}

    def maze(
        self,
        level: Level,
        rng: np.random.Generator,
        eval_index: int | None = None,
    ) -> Maze:
        """
        Args:
            level: 레벨.
            rng: 4단계 학습 미로 seed를 고르는 난수 생성기.
            eval_index: 평가 에피소드 번호. 주면 4단계는 평가용 미로(학습에서 안 본 미로)를 쓴다.
        """
        if level.stage != 4:
            if level not in self._fixed:
                self._fixed[level] = curriculum_maze(
                    level.stage, start_fraction=level.start_fraction
                )
            return self._fixed[level]
        rm = self.config.random_maze
        if eval_index is None:
            seed = int(rng.integers(rm.train_seeds))
        else:
            seed = rm.eval_seed_offset + eval_index
        maze = curriculum_maze(4, seed=seed, grid=rm.grid)
        if level.start_fraction != 1.0:
            (start,) = start_along_path(maze, [level.start_fraction])
            maze = dataclasses.replace(maze, start_m=start)
        return maze


# 보고용 평가(scripts/evaluate.py)가 쓰는 평가 미로 번호 범위의 최대 크기. 선택용은 이 간격 밖에서 고른다
REPORT_EVAL_MAZES_MAX = 1_000


def selection_config(
    config: CurriculumConfig, select_seed_offset: int
) -> CurriculumConfig:
    """best 선택용 평가 설정. 4단계 무작위 미로를 보고용 평가(`eval_seed_offset`부터)와 다른 번호에서 고른다.

    선택에 쓴 미로로 최종 성공률을 재면 가장 좋은 값을 고른 편향이 보고 수치에 섞인다.
    그래서 선택용 평가 미로는 학습 미로와도, 보고용 평가 미로와도 겹치지 않아야 한다.

    Raises:
        ValueError: 선택용 번호가 학습 미로 번호 범위나 보고용 평가 미로 번호 범위와 겹칠 수 있을 때.
    """
    random_maze = config.random_maze
    if select_seed_offset < random_maze.train_seeds:
        raise ValueError(
            f"선택용 미로 번호({select_seed_offset})가 학습 미로 번호 범위"
            f"(0~{random_maze.train_seeds - 1})와 겹친다"
        )
    if abs(select_seed_offset - random_maze.eval_seed_offset) < REPORT_EVAL_MAZES_MAX:
        raise ValueError(
            f"선택용 미로 번호({select_seed_offset})가 보고용 평가 미로 번호"
            f"({random_maze.eval_seed_offset}부터 최대 {REPORT_EVAL_MAZES_MAX}개)와 겹칠 수 있다"
        )
    return dataclasses.replace(
        config,
        random_maze=dataclasses.replace(
            random_maze, eval_seed_offset=select_seed_offset
        ),
    )


class LevelPicker:
    """환경 하나의 reset마다 레벨과 미로를 고른다. PPO·MAPPO 환경 래퍼가 함께 쓴다.

    - 학습(eval=False): review_prob 확률로 이전 레벨 중 하나를 고르고, 아니면 지금 레벨
    - 평가(eval=True): 항상 지금 레벨. 4단계는 reseed부터 센 에피소드 번호로 평가용 미로를
      차례로 써서, 같은 seed면 같은 미로들로 평가한다
    """

    def __init__(
        self, config: CurriculumConfig, level_index: int = 0, eval: bool = False
    ) -> None:
        self.config = config
        self.sampler = MazeSampler(config)
        self.eval = eval
        self.level_index = 0
        self.set_level(level_index)
        self.rng = np.random.default_rng()
        self.episode_level = level_index  # 지금 에피소드의 레벨 (복습이면 이전 레벨)
        self.eval_index = 0

    def set_level(self, level_index: int) -> None:
        if not 0 <= level_index < len(self.config.levels):
            raise ValueError(f"레벨 번호가 범위 밖이다: {level_index}")
        self.level_index = level_index

    def reseed(self, seed: int) -> None:
        # 출발 위치 노이즈(감싼 환경의 난수)와 다른 수열을 쓴다
        self.rng = np.random.default_rng([seed, 1])
        self.eval_index = 0

    def next_maze(self) -> Maze:
        """다음 에피소드의 레벨을 정하고 그 미로를 돌려준다."""
        self.episode_level = self._pick_level()
        level = self.config.levels[self.episode_level]
        eval_index = None
        if self.eval:
            eval_index = self.eval_index
            self.eval_index += 1
        return self.sampler.maze(level, self.rng, eval_index)

    def _pick_level(self) -> int:
        if (
            not self.eval
            and self.level_index > 0
            and self.rng.random() < self.config.review_prob
        ):
            return int(self.rng.integers(self.level_index))
        return self.level_index


class CurriculumEnv(gym.Wrapper):
    """reset마다 커리큘럼 레벨의 미로를 골라 감싼 환경(MazeTiltSingleEnv)에 넘긴다.

    - 레벨과 미로를 고르는 규칙은 `LevelPicker`
    - reset options에 "maze"가 있으면 그 미로를 그대로 쓴다
    """

    def __init__(
        self,
        env: gym.Env,
        config: CurriculumConfig,
        level_index: int = 0,
        eval: bool = False,
    ) -> None:
        super().__init__(env)
        self.config = config
        self.picker = LevelPicker(config, level_index, eval)

    @property
    def level_index(self) -> int:
        return self.picker.level_index

    def set_level(self, level_index: int) -> None:
        """다음 reset부터 쓸 레벨. 병렬 환경에서는 env_method("set_level", i)로 부른다."""
        self.picker.set_level(level_index)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.picker.reseed(seed)
        options = dict(options or {})
        if "maze" not in options:
            options["maze"] = self.picker.next_maze()
        obs, info = self.env.reset(seed=seed, options=options)
        info[LEVEL_KEY] = self.picker.episode_level
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info[LEVEL_KEY] = self.picker.episode_level
        return obs, reward, terminated, truncated, info


def episode_result(info: Mapping[str, Any]) -> tuple[int, bool]:
    """끝난 에피소드의 마지막 step info → (레벨 번호, 성공 여부)."""
    return int(info[LEVEL_KEY]), bool(info[InfoKeys.IS_SUCCESS])
