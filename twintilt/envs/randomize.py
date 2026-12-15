"""도메인 랜덤화 (docs/domain_randomization.md). 학습 전용이고 실물 실행 경로에는 들어가지 않는다.

- 기본은 꺼짐이다. `MazeTiltCore`에 `randomize`를 주지 않으면 이 모듈은 불리지 않고 난수도 뽑지 않는다
- 참값과 관측을 나눈다: 보상·성공·판 밖 판정은 참값, 정책이 보는 관측에만 노이즈와 지연을 넣는다
- 난수: 환경의 `numpy.random.Generator`를 소비하지 않는다. `reset` 시점의 상태를 해시해(`derive_rng`)
  에피소드 값용과 스텝 노이즈용 생성기를 따로 만든다. 그래서 켜고 꺼도 출발 위치가 같고,
  에피소드 길이와 상관없이 같은 seed의 n번째 에피소드는 같은 값을 받는다
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import yaml

from twintilt.sim.maze_model import BALL_BODY, REPO_ROOT

RANDOMIZE_YAML = REPO_ROOT / "configs" / "randomize.yaml"

EPISODE_KEYS = (
    "ball_mass_scale",
    "friction_slide_scale",
    "friction_roll_scale",
    "obs_delay_steps",
    "plate_delay_sec",
    "plate_max_rate_deg_per_sec",
)
STEP_KEYS = ("camera_noise_m",)

# 생성기 용도 (derive_rng의 tag). 값이 같으면 같은 숫자열이 나오므로 겹치지 않게 둔다
TAG_EPISODE = 1
TAG_STEP_NOISE = 2

# geom_friction 열: 미끄럼, 비틀림, 구름
FRICTION_SLIDE = 0
FRICTION_ROLL = 2

# 마찰 배수를 같이 곱하는 geom. 바닥·공·벽 (우선순위가 같은 geom끼리는 큰 쪽이 쓰이므로 함께 바꾼다)
FRICTION_GEOM_NAMES = ("ball", "board_floor")
FRICTION_GEOM_PREFIXES = ("outer_", "wall_")


@dataclass(frozen=True)
class RandomizationConfig:
    """configs/randomize.yaml. 범위는 (최소, 최대), None이면 그 항목을 끈다."""

    ball_mass_scale: tuple[float, float] | None = None
    friction_slide_scale: tuple[float, float] | None = None
    friction_roll_scale: tuple[float, float] | None = None
    obs_delay_steps: tuple[int, int] | None = None
    plate_delay_sec: tuple[float, float] | None = None
    plate_max_rate_deg_per_sec: tuple[float, float] | None = None
    camera_noise_m: float | None = None

    def __post_init__(self) -> None:
        for name in (
            "ball_mass_scale",
            "friction_slide_scale",
            "friction_roll_scale",
            "plate_max_rate_deg_per_sec",
        ):
            rng = getattr(self, name)
            if rng is not None and not 0 < rng[0] <= rng[1]:
                raise ValueError(f"{name}은 0 < 최소 <= 최대여야 합니다: {rng}")
        if self.plate_delay_sec is not None:
            lo, hi = self.plate_delay_sec
            if not 0 <= lo <= hi:
                raise ValueError(
                    f"plate_delay_sec는 0 <= 최소 <= 최대여야 합니다: {self.plate_delay_sec}"
                )
        if self.obs_delay_steps is not None:
            lo, hi = self.obs_delay_steps
            if not 0 <= lo <= hi or int(lo) != lo or int(hi) != hi:
                raise ValueError(
                    f"obs_delay_steps는 0 <= 최소 <= 최대인 정수여야 합니다: {self.obs_delay_steps}"
                )
        if self.camera_noise_m is not None and self.camera_noise_m < 0:
            raise ValueError(
                f"camera_noise_m은 0 이상이어야 합니다: {self.camera_noise_m}"
            )

    def to_dict(self) -> dict[str, Any]:
        """run_config에 저장하는 형식. `from_dict`로 되돌릴 수 있다."""
        raw = asdict(self)
        return {
            "episode": {k: _plain(raw[k]) for k in EPISODE_KEYS},
            "step": {k: _plain(raw[k]) for k in STEP_KEYS},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RandomizationConfig:
        """키가 빠지거나 모르는 키가 있으면 ValueError."""
        if set(data) != {"episode", "step"}:
            raise ValueError("randomize 최상위 키는 episode, step이어야 합니다")
        for section, keys in (("episode", EPISODE_KEYS), ("step", STEP_KEYS)):
            if not isinstance(data[section], dict) or set(data[section]) != set(keys):
                raise ValueError(
                    f"randomize {section} 키가 {list(keys)}와 같아야 합니다"
                )
        values = {**data["episode"], **data["step"]}
        return cls(
            ball_mass_scale=_pair(values["ball_mass_scale"]),
            friction_slide_scale=_pair(values["friction_slide_scale"]),
            friction_roll_scale=_pair(values["friction_roll_scale"]),
            obs_delay_steps=_pair(values["obs_delay_steps"], integer=True),
            plate_delay_sec=_pair(values["plate_delay_sec"]),
            plate_max_rate_deg_per_sec=_pair(values["plate_max_rate_deg_per_sec"]),
            camera_noise_m=_opt_float(values["camera_noise_m"]),
        )


def load_randomize_config(path: str | Path = RANDOMIZE_YAML) -> RandomizationConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"{path}: 표여야 합니다")
    return RandomizationConfig.from_dict(data)


def as_randomize_config(
    value: RandomizationConfig | dict[str, Any] | str | Path | None,
) -> RandomizationConfig | None:
    """None이면 꺼짐. 경로·dict·설정 객체를 받아 설정 객체로 바꾼다."""
    if value is None or isinstance(value, RandomizationConfig):
        return value
    if isinstance(value, dict):
        return RandomizationConfig.from_dict(value)
    return load_randomize_config(value)


@dataclass(frozen=True)
class EpisodeParams:
    """이번 에피소드에 뽑은 값. 항목을 끄면 1(배수)·0(지연)이다."""

    ball_mass_scale: float = 1.0
    friction_slide_scale: float = 1.0
    friction_roll_scale: float = 1.0
    obs_delay_steps: int = 0
    plate_delay_sec: float = 0.0
    # None이면 제한 없음
    plate_max_rate_deg_per_sec: float | None = None

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def derive_rng(rng: np.random.Generator, tag: int) -> np.random.Generator:
    """`rng`를 소비하지 않고, 지금 상태에서 독립적인 생성기를 만든다.

    상태를 SeedSequence로 해시하므로 에피소드마다 숫자열이 다르다 (`bit_generator.jumped()`는 에피소드마다
    같은 거리만 점프해서 이웃 에피소드의 숫자열이 밀려 겹친다). 기본 생성기(PCG64)만 지원한다.
    """
    state = rng.bit_generator.state
    if state["bit_generator"] != "PCG64":
        raise ValueError(f"PCG64만 지원합니다: {state['bit_generator']}")
    inner = state["state"]
    mask = (1 << 64) - 1
    words = []
    for key in ("state", "inc"):
        value = int(inner[key])
        words += [value & mask, value >> 64]
    return np.random.default_rng(np.random.SeedSequence([*words, int(tag)]))


class DomainRandomizer:
    """에피소드 값을 뽑고(`sample`), 모델에 적용하고(`apply`), 관측에 노이즈를 넣는다(`camera`)."""

    def __init__(self, config: RandomizationConfig) -> None:
        self.config = config
        self._model: mujoco.MjModel | None = None

    def bind(self, model: mujoco.MjModel) -> None:
        """모델의 원래 값을 보관한다. 모델을 새로 만들 때마다(미로 교체) 다시 부른다."""
        body = model.body(BALL_BODY)
        self._model = model
        self._ball_body = body.id
        self._mass0 = float(model.body_mass[body.id])
        self._inertia0 = model.body_inertia[body.id].copy()
        self._friction_ids = _friction_geom_ids(model)
        self._friction0 = model.geom_friction[self._friction_ids].copy()

    def sample(self, rng: np.random.Generator) -> EpisodeParams:
        """에피소드 값을 정해진 순서로 뽑는다. 꺼진 항목도 뽑아서(버려서) 다른 항목의 값이 같게 한다."""
        c = self.config
        mass = _uniform(rng, c.ball_mass_scale)
        slide = _uniform(rng, c.friction_slide_scale)
        roll = _uniform(rng, c.friction_roll_scale)
        delay = _integers(rng, c.obs_delay_steps)
        plate_delay = _uniform(rng, c.plate_delay_sec)
        plate_rate = _uniform(rng, c.plate_max_rate_deg_per_sec)
        return EpisodeParams(
            ball_mass_scale=1.0 if c.ball_mass_scale is None else mass,
            friction_slide_scale=1.0 if c.friction_slide_scale is None else slide,
            friction_roll_scale=1.0 if c.friction_roll_scale is None else roll,
            obs_delay_steps=0 if c.obs_delay_steps is None else delay,
            plate_delay_sec=0.0 if c.plate_delay_sec is None else plate_delay,
            plate_max_rate_deg_per_sec=(
                None if c.plate_max_rate_deg_per_sec is None else plate_rate
            ),
        )

    def apply(
        self, model: mujoco.MjModel, data: mujoco.MjData, params: EpisodeParams
    ) -> None:
        """보관한 원래 값에 곱한다 (누적되지 않는다). 부른 뒤에 `mj_resetData`로 상태를 다시 놓는다."""
        if model is not self._model:
            raise ValueError("bind한 모델과 다릅니다")
        model.body_mass[self._ball_body] = self._mass0 * params.ball_mass_scale
        model.body_inertia[self._ball_body] = self._inertia0 * params.ball_mass_scale
        friction = self._friction0.copy()
        friction[:, FRICTION_SLIDE] *= params.friction_slide_scale
        friction[:, FRICTION_ROLL] *= params.friction_roll_scale
        model.geom_friction[self._friction_ids] = friction
        mujoco.mj_setConst(model, data)

    def camera(self, rng: np.random.Generator, ball_pos_m: np.ndarray) -> np.ndarray:
        """공 위치(참값)에 카메라 노이즈를 더한 관측용 위치. 꺼져 있으면 그대로."""
        noise = self.config.camera_noise_m
        if noise is None:
            return ball_pos_m
        return ball_pos_m + rng.uniform(-noise, noise, size=2)


class ObsDelay:
    """관측 벡터를 `delay_steps` 제어 스텝 늦춘다. reset 때 첫 관측으로 채운다."""

    def __init__(self) -> None:
        self._buffer: deque[np.ndarray] = deque()
        self.delay_steps = 0

    def reset(self, delay_steps: int, first_obs: np.ndarray) -> np.ndarray:
        self.delay_steps = int(delay_steps)
        self._buffer = deque(
            [first_obs.copy() for _ in range(self.delay_steps + 1)],
            maxlen=self.delay_steps + 1,
        )
        return first_obs

    def push(self, obs: np.ndarray) -> np.ndarray:
        """새 관측을 넣고 `delay_steps` 스텝 전 관측을 돌려준다."""
        self._buffer.append(obs.copy())
        return self._buffer[0].copy()


class ActuatorResponse:
    """판 액추에이터의 응답. 목표 기울기를 지연시키고 변화율을 자른 ctrl을 물리 스텝마다 낸다.

    순서는 지연 → 변화율 제한이다 (명령이 늦게 도착하고, 액추에이터가 그 값을 따라간다).
    변화율 제한은 축(pitch, roll)마다 따로 건다. 지연은 물리 스텝(1 ms) 단위의 ctrl 기록으로 만든다.
    reset 때는 기록을 수평(0)으로 채운다.

    제어 스텝 동안 목표가 같으므로 `ctrl_block`이 그 구간의 ctrl을 한 번에 계산한다 (물리 스텝마다
    Python에서 계산하면 학습이 절반 가까이 느려진다).
    """

    def __init__(self) -> None:
        self.fast_path = True  # 시험에서 끄면 항상 물리 스텝마다 ctrl을 쓴다
        self.reset(0, None, 0.001)

    def reset(
        self, delay_steps: int, max_rate_rad_per_sec: float | None, dt: float
    ) -> None:
        self.delay_steps = int(delay_steps)
        self.max_step_rad = (
            None if max_rate_rad_per_sec is None else max_rate_rad_per_sec * dt
        )
        # 최근 delay_steps개 물리 스텝에 들어온 목표 (오래된 것부터). reset 때 수평(0)
        self._past = np.zeros((self.delay_steps, 2))
        self.applied = np.zeros(2)

    def ctrl_block(self, target: np.ndarray, n: int) -> np.ndarray:
        """목표 `target`(누적 목표 기울기 [rad], 2축)이 그대로인 n개 물리 스텝의 ctrl (n, 2)."""
        seq = np.concatenate([self._past, np.broadcast_to(target, (n, 2))])
        delayed = seq[:n]  # k번째 스텝에 도착하는 값 = delay_steps 스텝 전에 낸 목표
        if self.delay_steps:
            self._past = seq[n:]
        if self.max_step_rad is None:
            out = delayed.copy()
        else:
            out = np.empty((n, 2))
            step = self.max_step_rad
            for axis in range(2):
                a = float(self.applied[axis])
                column = delayed[:, axis].tolist()
                result = []
                for d in column:
                    # 축마다 최대 변화량 안에서 따라간다
                    a = d if abs(d - a) <= step else a + step if d > a else a - step
                    result.append(a)
                out[:, axis] = result
        self.applied = out[-1].copy()
        return out

    def command(self, target: np.ndarray) -> np.ndarray:
        """물리 스텝 하나의 ctrl."""
        return self.ctrl_block(target, 1)[0]

    def settled(self, target: np.ndarray) -> bool:
        """지금부터 `target`이 그대로면 ctrl이 더 변하지 않는다 (물리를 한 번에 진행해도 된다)."""
        return (
            self.fast_path
            and bool(np.array_equal(self.applied, target))
            and bool(np.all(self._past == target))
        )


def _friction_geom_ids(model: mujoco.MjModel) -> np.ndarray:
    ids = [model.geom(name).id for name in FRICTION_GEOM_NAMES]
    for i in range(model.ngeom):
        name = model.geom(i).name
        if name.startswith(FRICTION_GEOM_PREFIXES):
            ids.append(i)
    return np.array(ids)


def _uniform(rng: np.random.Generator, bounds: tuple[float, float] | None) -> float:
    lo, hi = (1.0, 1.0) if bounds is None else bounds
    return float(rng.uniform(lo, hi))


def _integers(rng: np.random.Generator, bounds: tuple[int, int] | None) -> int:
    lo, hi = (0, 0) if bounds is None else bounds
    return int(rng.integers(int(lo), int(hi) + 1))


def _pair(value: Any, integer: bool = False) -> tuple[Any, Any] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"[최소, 최대] 두 값이거나 null이어야 합니다: {value}")
    cast = int if integer else float
    return (cast(value[0]), cast(value[1]))


def _opt_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _plain(value: Any) -> Any:
    return list(value) if isinstance(value, tuple) else value
