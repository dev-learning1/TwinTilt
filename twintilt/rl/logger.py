"""TensorBoard 학습 기록. PPO(Stable-Baselines3)와 MAPPO가 같은 코드, 같은 태그로 기록한다.

- 실행 폴더와 태그 규칙: CONVENTIONS.md 7.5절
- 학습 코드는 `RunLogger`만 안다. SB3는 `RunLoggerCallback`, MAPPO는 `MappoLoggerAdapter`를 거치며,
  두 어댑터는 info를 넘기기만 하고 통계는 계산하지 않는다
- `global_step`은 **환경 스텝 수**다. 병렬 환경은 환경 수만큼 늘고(SB3의 `num_timesteps`와 같다),
  MAPPO의 에이전트 2개는 곱하지 않는다. 두 방식의 그래프 가로축이 같아야 하기 때문이다
- 보상은 info의 `reward_terms`(환경이 낸 원래 값)를 쓴다. 학습 쪽에서 보상을 정규화해도
  (VecNormalize 등) 기록은 바뀌지 않는다
"""

from __future__ import annotations

import math
import subprocess
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Protocol

import yaml
from tensorboard.summary import Writer

from twintilt.envs import ENV_VERSION
from twintilt.envs.core import InfoKeys
from twintilt.envs.env_multi import AGENTS
from twintilt.sim.maze_model import REPO_ROOT

ALGOS = ("ppo", "mappo")
LOGGER_CONFIG_KEYS = {"success_window", "flush_every_episodes"}
CONFIG_FILE = "config.yaml"
GIT_REV_FILE = "git_rev.txt"


class Tags:
    """TensorBoard 태그 (`<영역>/<지표>`). 태그 문자열은 여기에만 둔다.

    RunLogger가 에피소드마다 쓰는 태그:

    - TRAIN_EPISODE_REWARD: 에피소드 총보상 (= reward/* 합)
    - TRAIN_EPISODE_LENGTH: 에피소드 스텝 수
    - TRAIN_SUCCESS_RATE: 최근 success_window개 에피소드의 성공률 [0, 1]
    - reward(항목): RewardTerms 항목별 에피소드 합 (`reward/progress` 등)
    - ENV_TILT_CHANGE_MEAN_DEG: 스텝마다 |(Δθx, Δθy)| [deg]의 에피소드 평균 (±15°로 자르기 전 값)
    - ENV_BALL_OFF_BOARD: 에피소드에서 공이 판 밖으로 나간 횟수 (0이 아니면 버그)

    학습 코드가 `RunLogger.log_scalar`로 직접 쓰는 태그:

    - LOSS_POLICY, LOSS_VALUE: 정책·가치 손실
    - LOSS_ENTROPY: 정책 엔트로피 (SB3의 entropy_loss는 음수 엔트로피이므로 부호를 바꿔 쓴다)
    - EVAL_SUCCESS_RATE: 평가 성공률 [0, 1]
    - EVAL_MEAN_TIME_SEC: 평가에서 성공한 에피소드의 평균 시간 [s]
    - eval_prior_success_rate(단계): best 선택용으로 앞 단계를 평가한 성공률 [0, 1]
    - CURRICULUM_STAGE: 커리큘럼 단계 (1~4)
    - CURRICULUM_LEVEL: 커리큘럼 레벨 번호 (configs/curriculum.yaml의 levels 순서, 0부터)
    - CURRICULUM_START_FRACTION: 지금 레벨의 출발점 비율 f (1이면 원래 출발점)
    - CURRICULUM_LEVEL_SUCCESS_RATE: 지금 레벨의 최근 에피소드 성공률 (승급 판단 값, 복습 에피소드 제외)
    """

    TRAIN_EPISODE_REWARD = "train/episode_reward"
    TRAIN_EPISODE_LENGTH = "train/episode_length"
    TRAIN_SUCCESS_RATE = "train/success_rate"
    ENV_TILT_CHANGE_MEAN_DEG = "env/tilt_change_mean_deg"
    ENV_BALL_OFF_BOARD = "env/ball_off_board"
    LOSS_POLICY = "loss/policy"
    LOSS_VALUE = "loss/value"
    LOSS_ENTROPY = "loss/entropy"
    EVAL_SUCCESS_RATE = "eval/success_rate"
    EVAL_MEAN_TIME_SEC = "eval/mean_time_sec"
    CURRICULUM_STAGE = "curriculum/stage"
    CURRICULUM_LEVEL = "curriculum/level"
    CURRICULUM_START_FRACTION = "curriculum/start_fraction"
    CURRICULUM_LEVEL_SUCCESS_RATE = "curriculum/level_success_rate"

    @staticmethod
    def eval_prior_success_rate(stage: int) -> str:
        """앞 단계 평가 성공률의 태그 (`eval/prior_stage<단계>_success_rate`)."""
        return f"eval/prior_stage{stage}_success_rate"

    @staticmethod
    def reward(term: str) -> str:
        """보상 항목 이름(RewardTerms 필드)의 태그."""
        return f"reward/{term}"


class RunDirectory:
    """실행 폴더 `<root>/<algo>/env-v<ENV_VERSION>/<exp_id>_s<seed>/`와 그 안의 기록 파일."""

    def __init__(
        self, algo: str, exp_id: str, seed: int, root: str | Path = "runs"
    ) -> None:
        if algo not in ALGOS:
            raise ValueError(f"algo는 {ALGOS} 중 하나여야 합니다: {algo!r}")
        if not exp_id or Path(exp_id).name != exp_id:
            raise ValueError(f"exp_id는 폴더 이름 한 개여야 합니다: {exp_id!r}")
        self.path = Path(root) / algo / f"env-v{ENV_VERSION}" / f"{exp_id}_s{int(seed)}"

    def create(self, config: Mapping[str, Any], resume: bool = False) -> None:
        """폴더를 만들고 config.yaml과 git_rev.txt를 쓴다.

        Args:
            config: 그 실행에 쓴 설정. yaml.safe_dump로 쓸 수 있는 값만 담는다.
            resume: True면 있는 실행을 이어 쓴다. 처음 파일은 두고
                config_resume<N>.yaml, git_rev_resume<N>.txt를 더한다.

        Raises:
            FileExistsError: resume이 아닌데 폴더에 파일이 있을 때.
            FileNotFoundError: resume인데 이어 쓸 실행이 없을 때.
        """
        suffix = ""
        if resume:
            if not (self.path / CONFIG_FILE).is_file():
                raise FileNotFoundError(f"이어 쓸 실행 폴더가 없습니다: {self.path}")
            count = len(list(self.path.glob("config_resume*.yaml")))
            suffix = f"_resume{count + 1}"
        elif self.path.exists() and any(self.path.iterdir()):
            raise FileExistsError(f"이미 기록이 있는 실행 폴더입니다: {self.path}")
        text = yaml.safe_dump(dict(config), allow_unicode=True, sort_keys=False)
        self.path.mkdir(parents=True, exist_ok=True)
        for name, content in (
            (CONFIG_FILE, text),
            (GIT_REV_FILE, git_revision() + "\n"),
        ):
            stem, extension = name.split(".")
            target = self.path / f"{stem}{suffix}.{extension}"
            target.write_text(content, encoding="utf-8")


def git_revision(repo: str | Path = REPO_ROOT) -> str:
    """git 커밋 해시. 커밋하지 않은 변경(추적 안 되는 파일 포함)이 있으면 "-dirty"를 붙인다.

    git 저장소가 아니거나 git이 없으면 "unknown".
    """

    def run(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        revision = run("rev-parse", "HEAD")
        return f"{revision}-dirty" if run("status", "--porcelain") else revision
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


class ScalarWriter(Protocol):
    """스칼라 기록 대상."""

    def add_scalar(self, tag: str, value: float, step: int) -> None: ...

    def flush(self) -> None: ...

    def close(self) -> None: ...


class TensorBoardWriter:
    """TensorBoard 이벤트 파일에 쓴다.

    torch.utils.tensorboard(torch 필요)나 tensorboardX(패키지 추가) 대신 tensorboard 패키지의
    공개 Writer를 쓴다. 보려면 어차피 tensorboard가 필요해서 의존성이 늘지 않는다.
    """

    def __init__(self, log_dir: str | Path) -> None:
        self._writer = Writer(str(log_dir))

    def add_scalar(self, tag: str, value: float, step: int) -> None:
        self._writer.add_scalar(tag, value, step)

    def flush(self) -> None:
        self._writer.flush()

    def close(self) -> None:
        self._writer.close()


class InMemoryWriter:
    """시험용. 기록을 `records`에 (tag, value, step)로 모은다."""

    def __init__(self) -> None:
        self.records: list[tuple[str, float, int]] = []
        self.flush_count = 0
        self.closed = False

    def add_scalar(self, tag: str, value: float, step: int) -> None:
        self.records.append((tag, float(value), int(step)))

    def flush(self) -> None:
        self.flush_count += 1

    def close(self) -> None:
        self.closed = True

    def values(self, tag: str) -> list[float]:
        """그 태그에 기록한 값 (기록 순서)."""
        return [value for name, value, _ in self.records if name == tag]


class RecentMean:
    """최근 window개 값의 평균. 학습 성공률과 평가 지표에 함께 쓴다."""

    def __init__(self, window: int) -> None:
        if window <= 0:
            raise ValueError(f"window는 양수여야 합니다: {window}")
        self._values: deque[float] = deque(maxlen=window)

    def add(self, value: float) -> None:
        self._values.append(float(value))

    @property
    def mean(self) -> float:
        """평균. 값이 없으면 nan."""
        return sum(self._values) / len(self._values) if self._values else math.nan


@dataclass
class EpisodeStats:
    """에피소드 하나의 누적값."""

    length: int = 0
    reward_total: float = 0.0
    reward_sums: dict[str, float] = field(default_factory=dict)
    tilt_change_sum_deg: float = 0.0
    ball_off_board_count: int = 0
    success: bool = False

    def add(self, info: Mapping[str, Any]) -> None:
        """step이 돌려준 info 하나를 더한다 (reset의 info는 넘기지 않는다)."""
        terms = info[InfoKeys.REWARD_TERMS]
        self.length += 1
        self.reward_total += terms.total
        for term in fields(terms):
            self.reward_sums[term.name] = self.reward_sums.get(term.name, 0.0) + (
                getattr(terms, term.name)
            )
        delta_x_rad, delta_y_rad = info[InfoKeys.DELTA_TILT_RAD]
        self.tilt_change_sum_deg += math.degrees(math.hypot(delta_x_rad, delta_y_rad))
        self.ball_off_board_count += bool(info[InfoKeys.BALL_OFF_BOARD])
        self.success = bool(info[InfoKeys.IS_SUCCESS])

    def summary(self) -> dict[str, float]:
        """태그 → 값. 최근 성공률은 여러 에피소드의 값이라 RunLogger가 계산한다."""
        if not self.length:
            raise RuntimeError("스텝이 하나도 없는 에피소드입니다")
        return {
            Tags.TRAIN_EPISODE_REWARD: self.reward_total,
            Tags.TRAIN_EPISODE_LENGTH: float(self.length),
            **{Tags.reward(name): value for name, value in self.reward_sums.items()},
            Tags.ENV_TILT_CHANGE_MEAN_DEG: self.tilt_change_sum_deg / self.length,
            Tags.ENV_BALL_OFF_BOARD: float(self.ball_off_board_count),
        }


def load_logger_config(path: str | Path) -> dict[str, int]:
    """configs/logger.yaml을 RunLogger의 생성자 인자로 읽는다. 빠지거나 모르는 키는 ValueError."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != LOGGER_CONFIG_KEYS:
        raise ValueError(f"{path}: 키가 {sorted(LOGGER_CONFIG_KEYS)}와 같아야 합니다")
    return {key: int(value) for key, value in data.items()}


class RunLogger:
    """학습 실행 하나의 기록. `with RunLogger(...) as logger:`로 쓴다.

    병렬 환경은 환경 번호(env_index)마다 에피소드 통계를 따로 모은다.
    """

    def __init__(
        self,
        algo: str,
        exp_id: str,
        seed: int,
        config: Mapping[str, Any],
        root: str | Path = "runs",
        writer: ScalarWriter | None = None,
        success_window: int = 100,
        flush_every_episodes: int = 10,
        resume: bool = False,
    ) -> None:
        """
        Args:
            algo: "ppo" 또는 "mappo".
            exp_id: 실험 ID (예: "E-05").
            seed: 난수 시드.
            config: 이 실행에 쓴 설정. config.yaml로 저장한다.
            root: 실행 폴더의 최상위 경로.
            writer: 기록 대상. None이면 실행 폴더에 TensorBoard 파일을 쓴다.
            success_window: train/success_rate에 쓰는 최근 에피소드 수.
            flush_every_episodes: 이만큼의 에피소드마다 파일에 내려쓴다.
            resume: 있는 실행 폴더를 이어 쓴다. 최근 성공률 창은 새로 시작한다.
        """
        if flush_every_episodes <= 0:
            raise ValueError(
                f"flush_every_episodes는 양수여야 합니다: {flush_every_episodes}"
            )
        self._recent_success = RecentMean(success_window)
        self.run_dir = RunDirectory(algo, exp_id, seed, root)
        self.run_dir.create(config, resume)
        self.writer = TensorBoardWriter(self.run_dir.path) if writer is None else writer
        self._flush_every = flush_every_episodes
        self._episode_count = 0
        self._stats: dict[int, EpisodeStats] = {}
        self._closed = False

    @property
    def success_rate(self) -> float:
        """최근 success_window개 에피소드의 성공률. 끝난 에피소드가 없으면 nan."""
        return self._recent_success.mean

    def on_step(
        self, info: Mapping[str, Any], global_step: int, env_index: int = 0
    ) -> None:
        """step info 하나를 그 환경의 에피소드 통계에 더한다."""
        self._stats.setdefault(env_index, EpisodeStats()).add(info)

    def on_episode_end(self, global_step: int, env_index: int = 0) -> None:
        """그 환경의 에피소드 태그를 기록하고 통계를 비운다."""
        stats = self._stats.pop(env_index, None)
        if stats is None:
            raise RuntimeError(f"환경 {env_index}에 모은 스텝이 없습니다")
        self._recent_success.add(stats.success)
        summary = stats.summary()
        summary[Tags.TRAIN_SUCCESS_RATE] = self._recent_success.mean
        for tag, value in summary.items():
            self.log_scalar(tag, value, global_step)
        self._episode_count += 1
        if self._episode_count % self._flush_every == 0:
            self.writer.flush()

    def record(
        self,
        info: Mapping[str, Any],
        done: bool,
        global_step: int,
        env_index: int = 0,
    ) -> None:
        """on_step 뒤, 에피소드가 끝났으면 on_episode_end. 어댑터가 쓴다."""
        self.on_step(info, global_step, env_index)
        if done:
            self.on_episode_end(global_step, env_index)

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        """손실·평가 값 등을 직접 기록한다. tag는 Tags의 상수를 쓴다."""
        self.writer.add_scalar(tag, value, step)

    def flush(self) -> None:
        self.writer.flush()

    def close(self) -> None:
        """기록을 닫는다. 끝나지 않은 에피소드는 버린다. 여러 번 불러도 된다."""
        if not self._closed:
            self.writer.flush()
            self.writer.close()
            self._closed = True

    def __enter__(self) -> RunLogger:  # noqa: PYI034 (3.10에는 typing.Self가 없다)
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class MappoLoggerAdapter:
    """MAPPO 학습 루프용. PettingZoo parallel step의 결과를 RunLogger에 넘긴다.

    두 에이전트의 info와 종료 값은 같으므로 첫 에이전트(arm_l) 것만 한 번 기록한다.
    """

    def __init__(self, run_logger: RunLogger) -> None:
        self.run_logger = run_logger

    def on_step(
        self,
        infos: Mapping[str, Mapping[str, Any]],
        terminations: Mapping[str, bool],
        truncations: Mapping[str, bool],
        global_step: int,
        env_index: int = 0,
    ) -> None:
        agent = AGENTS[0]
        done = terminations[agent] or truncations[agent]
        self.run_logger.record(infos[agent], done, global_step, env_index)


def _build_sb3_callback() -> type:
    """stable-baselines3는 선택 의존성이라 콜백을 처음 쓸 때 만든다."""
    from stable_baselines3.common.callbacks import BaseCallback

    class RunLoggerCallback(BaseCallback):
        """SB3 학습용 콜백: `model.learn(..., callback=RunLoggerCallback(run_logger))`.

        RunLogger는 만든 쪽에서 닫는다.
        """

        def __init__(self, run_logger: RunLogger, verbose: int = 0) -> None:
            super().__init__(verbose)
            self.run_logger = run_logger

        def _on_step(self) -> bool:
            steps = zip(self.locals["infos"], self.locals["dones"])
            for env_index, (info, done) in enumerate(steps):
                self.run_logger.record(info, done, self.num_timesteps, env_index)
            return True

        def _on_training_end(self) -> None:
            self.run_logger.flush()

    return RunLoggerCallback


def __getattr__(name: str) -> Any:
    # `from twintilt.rl.logger import RunLoggerCallback`을 쓸 때만 SB3를 import한다
    if name == "RunLoggerCallback":
        globals()[name] = _build_sb3_callback()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
