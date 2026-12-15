"""단일 환경(PPO)과 멀티 환경(MAPPO)이 함께 쓰는 미로판 시뮬레이션 코어.

"같은 환경, 같은 관측, 같은 보상"(docs/역할 분담.md)을 지키기 위해 아래 계산은 모두 여기 한 곳에서 한다.
Gymnasium·PettingZoo 래퍼(`env_single.py`, `env_multi.py`)는 행동을 4차원으로 모아 `step`에 넘기고,
결과를 각 라이브러리 형식으로 바꾸기만 한다.

- 행동 4차원 → Δθ → 누적 목표 기울기: C++ `tilt_action` (obs_spec 4절)
- 물리: 제어 한 스텝(0.05 s)에 MuJoCo 50스텝 (obs_spec 5절)
- 관측 11차원: C++ `ObsBuilder` + 거리맵 (obs_spec 3절)
- 보상: `reward.py` (obs_spec 7절)
- 시작·성공·시간 초과·판 밖 종료 (obs_spec 6절). 성공은 공이 출구 원에 들어가는 순간의 속도로 판정하므로
  출구 근처에서는 물리 스텝마다 원 진입을 확인한다
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import twintilt_core

from twintilt.envs.obs import load_env_config, make_obs_config
from twintilt.envs.randomize import (
    TAG_EPISODE,
    TAG_STEP_NOISE,
    ActuatorResponse,
    DomainRandomizer,
    EpisodeParams,
    ObsDelay,
    RandomizationConfig,
    as_randomize_config,
    derive_rng,
)
from twintilt.envs.reward import (
    MAX_STEP_TILT_DEG,
    RewardConfig,
    RewardTerms,
    compute_reward,
    load_reward_config,
)
from twintilt.sim.distance_map import make_distance_map
from twintilt.sim.maze_model import (
    REPO_ROOT,
    Maze,
    ball_pos_board_m,
    build_model,
    load_maze,
    reset_ball,
)

ENV_YAML = REPO_ROOT / "configs" / "env.yaml"
REWARD_YAML = REPO_ROOT / "configs" / "reward.yaml"
DEFAULT_MAZE_YAML = REPO_ROOT / "configs" / "mazes" / "curriculum_1_empty.yaml"

# 출구 원 진입을 물리 스텝마다 확인할지 정하는 거리 여유. 공이 한 제어 스텝 동안 (지금 속도 + 이 값)으로
# 움직여도 원에 닿지 못하면 확인을 건너뛰고 한 번에 진행한다 [m/s]. 15° 경사에서 0.05 s 동안 붙는 속도는
# 0.1 m/s 미만이므로 넉넉하게 잡았다
EXIT_CHECK_SPEED_MARGIN_MPS = 1.0

# 공 중심이 판 안쪽 경계에서 이만큼 더 나가거나 바닥 아래로 내려가면 판 밖으로 본다 [m] (obs_spec 6절)
OFF_BOARD_MARGIN_M = 0.010

RENDER_CAMERA = "top"
RENDER_SIZE_PX = 480

PITCH_JOINT = "gimbal_pitch"
ROLL_JOINT = "gimbal_roll"
PITCH_ACTUATOR = "pitch"
ROLL_ACTUATOR = "roll"


class InfoKeys:
    """reset·step이 돌려주는 info의 키. 환경과 학습 기록(twintilt.rl.logger)이 함께 쓴다."""

    STEP = "step"
    MAZE = "maze"
    BALL_POS_M = "ball_pos_m"
    PATH_DIST_M = "path_dist_m"
    TILT_TARGET_RAD = "tilt_target_rad"
    IS_SUCCESS = "is_success"
    BALL_OFF_BOARD = "ball_off_board"  # 생기면 버그 (obs_spec 6절)
    DELTA_TILT_RAD = "delta_tilt_rad"  # step만
    REWARD_TERMS = "reward_terms"  # step만
    # 이번 스텝에 공이 출구 원에 들어간 순간의 속도 [m/s]. 들어가지 않았으면 None. step만
    EXIT_ENTRY_SPEED_MPS = "exit_entry_speed_mps"
    # 이번 에피소드에 뽑은 랜덤화 값 (dict). 랜덤화를 켰을 때만 있다
    RANDOMIZATION = "randomization"


@dataclass(frozen=True)
class EpisodeConfig:
    """configs/env.yaml의 episode 표."""

    max_steps: int = 1200
    start_noise_m: float = 0.003
    success_max_speed_mps: float | None = None


@dataclass
class StepResult:
    """제어 한 스텝의 결과. 래퍼가 라이브러리 형식으로 바꾼다."""

    obs: np.ndarray  # (11,) float32
    reward: RewardTerms
    terminated: bool  # 성공 또는 판 밖
    truncated: bool  # 시간 초과
    info: dict[str, Any] = field(default_factory=dict)


def make_tilt_action_config(
    env_config: dict[str, Any],
) -> twintilt_core.TiltActionConfig:
    """env.yaml(deg 단위)로 C++ TiltActionConfig(SI 단위)를 만든다."""
    config = twintilt_core.TiltActionConfig()
    config.max_step_tilt_rad = math.radians(
        float(env_config["action"]["max_step_tilt_deg"])
    )
    config.max_tilt_rad = math.radians(float(env_config["max_tilt_deg"]))
    config.handle_span_m = float(env_config["action"]["handle_span_m"])
    twintilt_core.validate_tilt_action_config(config)
    return config


def make_episode_config(env_config: dict[str, Any]) -> EpisodeConfig:
    raw = env_config["episode"]
    speed = raw["success_max_speed_mps"]
    config = EpisodeConfig(
        max_steps=int(raw["max_steps"]),
        start_noise_m=float(raw["start_noise_m"]),
        success_max_speed_mps=None if speed is None else float(speed),
    )
    if config.max_steps <= 0 or config.start_noise_m < 0:
        raise ValueError(f"episode 설정이 잘못되었습니다: {config}")
    if config.success_max_speed_mps is not None and config.success_max_speed_mps <= 0:
        raise ValueError(
            f"success_max_speed_mps는 양수 또는 null이어야 합니다: {config}"
        )
    return config


class MazeTiltCore:
    """미로판 한 개의 시뮬레이션. 행동은 항상 4차원 (arm_l 높이, arm_l 손목, arm_r 높이, arm_r 손목).

    사용 순서: `reset(rng)` → `step(action)` 반복 → 끝나면(`terminated` 또는 `truncated`) 다시 `reset`.
    미로를 바꾸려면(커리큘럼) `reset(rng, maze=...)`에 새 미로를 넘긴다. 모델과 거리맵을 그때만 다시 만든다.
    """

    def __init__(
        self,
        maze: Maze | str | Path | None = None,
        env_config: dict[str, Any] | str | Path | None = None,
        reward_config: RewardConfig | str | Path | None = None,
        randomize: RandomizationConfig | dict[str, Any] | str | Path | None = None,
    ) -> None:
        """
        Args:
            maze: 미로 또는 미로 yaml 경로. None이면 커리큘럼 1단계(벽 없는 판).
            env_config: load_env_config 결과 또는 env.yaml 경로. None이면 configs/env.yaml.
            reward_config: 보상 계수 또는 reward.yaml 경로. None이면 configs/reward.yaml.
            randomize: 도메인 랜덤화 설정 또는 randomize.yaml 경로. None이면 꺼짐(난수도 뽑지 않는다).
        """
        if env_config is None or isinstance(env_config, (str, Path)):
            env_config = load_env_config(env_config or ENV_YAML)
        if reward_config is None or isinstance(reward_config, (str, Path)):
            reward_config = load_reward_config(reward_config or REWARD_YAML)
        self.env_config = env_config
        self.reward_config = reward_config
        self.episode_config = make_episode_config(env_config)
        self.action_config = make_tilt_action_config(env_config)
        self.control_period_sec = float(env_config["control_period_sec"])
        if not math.isclose(
            float(env_config["action"]["max_step_tilt_deg"]), MAX_STEP_TILT_DEG
        ):
            # 보상의 부드러움 감점(u = Δθ / 1°)이 같은 값을 쓴다
            raise ValueError(
                "env.yaml action.max_step_tilt_deg가 reward.MAX_STEP_TILT_DEG와 다릅니다"
            )

        self.maze: Maze | None = None
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self.distance_map: twintilt_core.DistanceMap | None = None
        self.obs_builder: twintilt_core.ObsBuilder | None = None
        self.n_substeps = 0
        self._renderer: mujoco.Renderer | None = None
        self.randomize_config = as_randomize_config(randomize)
        self.randomizer = (
            None
            if self.randomize_config is None
            else DomainRandomizer(self.randomize_config)
        )
        self.episode_params: EpisodeParams | None = None
        self._noise_rng: np.random.Generator | None = None
        self._obs_delay = ObsDelay()
        self._actuator = ActuatorResponse()
        self._set_maze(_as_maze(maze))

        self.step_count = 0
        self.tilt_target_rad = np.zeros(2)
        self.ball_pos_m = np.zeros(2)
        self.path_dist_m = 0.0
        self.in_exit = False  # 공이 출구 원 안에 있는지 (원 진입 판정용)
        self.needs_reset = True

    # ── 에피소드 ────────────────────────────────────────────────

    def reset(
        self,
        rng: np.random.Generator,
        maze: Maze | str | Path | None = None,
        start_m: Sequence[float] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """판을 수평으로 두고 공을 출발점(± start_noise_m)에 정지 상태로 놓는다.

        Args:
            rng: 출발 위치 노이즈에 쓰는 난수 생성기. 랜덤화를 켜도 이 생성기에서는 출발 노이즈만 뽑는다
                (랜덤화 값은 이 생성기의 상태에서 따로 만든 생성기로 뽑는다).
            maze: 바꿀 미로. None이면 지금 미로를 그대로 쓴다.
            start_m: (2,) 출발점 [m]. None이면 미로의 start_m. 노이즈는 여기에 더한다.

        Returns:
            (관측 (11,) float32, info)
        """
        if maze is not None:
            new_maze = _as_maze(maze)
            if new_maze != self.maze:
                self._set_maze(new_maze)
        assert (
            self.maze is not None and self.model is not None and self.data is not None
        )

        if self.randomizer is not None:
            # 출발 노이즈를 뽑기 전 상태에서 만든다. 어느 쪽이든 rng는 소비하지 않는다
            self.episode_params = self.randomizer.sample(derive_rng(rng, TAG_EPISODE))
            self._noise_rng = derive_rng(rng, TAG_STEP_NOISE)
            self.randomizer.apply(self.model, self.data, self.episode_params)

        base = np.asarray(
            self.maze.start_m if start_m is None else start_m, dtype=float
        )
        noise = self.episode_config.start_noise_m
        start = base + rng.uniform(-noise, noise, size=2)
        reset_ball(self.model, self.data, (float(start[0]), float(start[1])))

        self.step_count = 0
        self.tilt_target_rad = np.zeros(2)
        self.data.ctrl[self._act_ids] = self.tilt_target_rad
        if self.randomizer is not None:
            p = self.episode_params
            rate = p.plate_max_rate_deg_per_sec
            self._actuator.reset(
                round(p.plate_delay_sec / self.model.opt.timestep),
                None if rate is None else math.radians(rate),
                self.model.opt.timestep,
            )
        # 출발점이 원 안이어도 밖에 있던 것으로 둔다. 그러면 첫 물리 스텝에서 정지 상태로 들어간 것으로 본다
        self.in_exit = False
        self.obs_builder.reset()
        obs = self._observe()
        if self.randomizer is not None:
            obs = self._obs_delay.reset(self.episode_params.obs_delay_steps, obs)
        self.needs_reset = False
        return obs, self._info(success=False, off_board=False)

    def step(self, action: Sequence[float]) -> StepResult:
        """제어 한 스텝(0.05 s)을 진행한다.

        Args:
            action: (4,) (arm_l 높이, arm_l 손목, arm_r 높이, arm_r 손목), 각 [-1, 1].
                범위 밖 값은 C++ 쪽에서 [-1, 1]로 자른다.
        """
        if self.needs_reset:
            raise RuntimeError(
                "에피소드가 끝났거나 시작하지 않았습니다. reset()을 먼저 부르세요"
            )
        action = np.asarray(action, dtype=float)
        if action.shape != (4,):
            raise ValueError(f"행동은 (4,)이어야 합니다: {action.shape}")

        delta = np.asarray(
            twintilt_core.delta_tilt_from_action(action, self.action_config)
        )
        self.tilt_target_rad = np.asarray(
            twintilt_core.accumulate_tilt_target(
                self.tilt_target_rad, delta, self.action_config
            )
        )
        if self.randomizer is None:
            self.data.ctrl[self._act_ids] = self.tilt_target_rad
        entry_speed = self._simulate_control_step()
        self.step_count += 1

        prev_path_dist_m = self.path_dist_m
        obs = self._observe()
        if self.randomizer is not None:
            obs = self._obs_delay.push(obs)
        off_board = self._ball_off_board()
        success = (not off_board) and self._is_success(entry_speed)
        truncated = self.step_count >= self.episode_config.max_steps and not (
            success or off_board
        )
        terminated = success or off_board
        reward = compute_reward(
            prev_path_dist_m,
            self.path_dist_m,
            delta,
            success=success,
            timeout=truncated,
            config=self.reward_config,
        )
        self.needs_reset = terminated or truncated
        info = self._info(success=success, off_board=off_board)
        info[InfoKeys.DELTA_TILT_RAD] = delta
        info[InfoKeys.REWARD_TERMS] = reward
        info[InfoKeys.EXIT_ENTRY_SPEED_MPS] = entry_speed
        return StepResult(obs, reward, terminated, truncated, info)

    # ── 상태 읽기 ───────────────────────────────────────────────

    def tilt_rad(self) -> np.ndarray:
        """측정한 판 기울기 (pitch, roll) [rad] = 가상 짐벌 관절 각도."""
        return self.data.qpos[self._tilt_qadr].copy()

    def ball_vel_mps(self) -> np.ndarray:
        """공 중심 속도 (x, y) [m/s], 판 좌표계."""
        site = self.data.site("board_origin")
        vel = self.data.joint("ball_free").qvel[:3]
        return (site.xmat.reshape(3, 3).T @ vel)[:2].copy()

    # ── 화면 ────────────────────────────────────────────────────

    def render_rgb(self) -> np.ndarray:
        """천장 카메라(`top`) 영상 (H, W, 3) uint8. OpenGL(EGL·OSMesa)이 필요하다."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, RENDER_SIZE_PX, RENDER_SIZE_PX)
        self._renderer.update_scene(self.data, camera=RENDER_CAMERA)
        return self._renderer.render()

    def close(self) -> None:
        """렌더러를 닫는다. 다시 render_rgb를 부르면 새로 만든다."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # ── 내부 ────────────────────────────────────────────────────

    def _set_maze(self, maze: Maze) -> None:
        self.close()  # 렌더러는 모델에 묶여 있어 미로가 바뀌면 새로 만든다
        self.maze = maze
        self.model = build_model(maze)
        self.data = mujoco.MjData(self.model)
        steps = self.control_period_sec / self.model.opt.timestep
        self.n_substeps = round(steps)
        if self.n_substeps < 1 or not math.isclose(
            steps, self.n_substeps, rel_tol=1e-9
        ):
            raise ValueError(
                f"제어 주기 {self.control_period_sec}s가 물리 스텝 {self.model.opt.timestep}s의 "
                "정수배가 아닙니다"
            )
        self._act_ids = np.array(
            [
                self.model.actuator(PITCH_ACTUATOR).id,
                self.model.actuator(ROLL_ACTUATOR).id,
            ]
        )
        self._tilt_qadr = np.array(
            [
                self.model.joint(PITCH_JOINT).qposadr[0],
                self.model.joint(ROLL_JOINT).qposadr[0],
            ]
        )
        self.distance_map = make_distance_map(maze)
        self.obs_builder = twintilt_core.ObsBuilder(
            make_obs_config(self.env_config, maze.board_size_m), self.distance_map
        )
        if self.randomizer is not None:
            self.randomizer.bind(self.model)
        self.needs_reset = True

    def _observe(self) -> np.ndarray:
        """참값(`ball_pos_m`, `path_dist_m`: 보상·성공 판정)과 관측을 나눠 계산한다.

        랜덤화를 켜면 관측에만 카메라 노이즈를 넣는다. 지연은 부르는 쪽(reset·step)이 넣는다.
        """
        x, y, _ = ball_pos_board_m(self.data)
        self.ball_pos_m = np.array([x, y])
        self.path_dist_m = float(self.distance_map.query(self.ball_pos_m).path_dist_m)
        seen_pos_m = self.ball_pos_m
        if self.randomizer is not None:
            seen_pos_m = self.randomizer.camera(self._noise_rng, self.ball_pos_m)
        return self.obs_builder.build(seen_pos_m, self.tilt_rad())

    def _exit_dist_m(self) -> float:
        """공 중심에서 출구 중심까지 판 좌표계 거리 [m]."""
        x, y, _ = ball_pos_board_m(self.data)
        ex, ey = self.maze.exit_m
        return math.hypot(x - ex, y - ey)

    def _simulate_control_step(self) -> float | None:
        """물리를 제어 한 스텝만큼 진행하고, 그사이 공이 출구 원에 들어간 순간의 속도 [m/s]를 돌려준다.

        원 밖 → 안으로 넘어간 첫 물리 스텝의 속도다. 0.55 m/s 공은 제어 한 스텝(0.05 s)에 약 27 mm를 가므로
        제어 스텝 끝에서 재면 벽에 튕겨 느려진 속도를 읽는다 (obs_spec 9절 3번). 들어가지 않았으면 None.
        """
        radius = self.maze.exit_radius_m
        speed = float(np.linalg.norm(self.ball_vel_mps()))
        reach = (speed + EXIT_CHECK_SPEED_MARGIN_MPS) * self.control_period_sec
        if not self.in_exit and self._exit_dist_m() - radius > reach:
            # 이번 제어 스텝 안에는 원에 닿을 수 없다
            self._step_physics(self.n_substeps)
            return None

        entry_speed = None
        for _ in range(self.n_substeps):
            self._step_physics(1)
            inside = self._exit_dist_m() <= radius
            if inside and not self.in_exit:
                speed = float(np.linalg.norm(self.ball_vel_mps()))
                # 한 제어 스텝에 여러 번 들어가면 성공이 되는 진입을 먼저 쓴다
                if entry_speed is None or (
                    not self._is_success(entry_speed) and self._is_success(speed)
                ):
                    entry_speed = speed
            self.in_exit = inside
        return entry_speed

    def _step_physics(self, n: int) -> None:
        """물리 스텝 n개를 진행한다. 랜덤화를 켜면 물리 스텝마다 판 응답(지연·변화율 제한)을 거친 ctrl을 쓴다.

        지연이 지나고 ctrl이 목표에 닿아 더 변하지 않으면 한 번에 진행한다.
        """
        if self.randomizer is None:
            mujoco.mj_step(self.model, self.data, nstep=n)
            return
        actuator, target = self._actuator, self.tilt_target_rad
        if actuator.settled(target):
            self.data.ctrl[self._act_ids] = actuator.applied
            mujoco.mj_step(self.model, self.data, nstep=n)
            return
        ctrl = actuator.ctrl_block(target, n)
        # ctrl이 같은 연속 구간(지연 중, 목표에 닿은 뒤)은 묶어서 진행한다
        starts = [0, *(np.flatnonzero((ctrl[1:] != ctrl[:-1]).any(axis=1)) + 1), n]
        for begin, end in itertools.pairwise(starts):
            self.data.ctrl[self._act_ids] = ctrl[begin]
            mujoco.mj_step(self.model, self.data, nstep=end - begin)

    def _is_success(self, entry_speed: float | None) -> bool:
        """이번 스텝에 공이 출구 원에 들어갔고 그 순간 속도가 상한 이하면 성공 (obs_spec 6절).

        빠르게 들어간 공은 실패로 끝내지 않는다. 원 밖으로 나갔다가 천천히 다시 들어오면 성공이다.
        """
        if entry_speed is None:
            return False
        cap = self.episode_config.success_max_speed_mps
        return cap is None or entry_speed <= cap

    def _ball_off_board(self) -> bool:
        x, y, z = ball_pos_board_m(self.data)
        hx, hy = self.maze.board_size_m[0] / 2, self.maze.board_size_m[1] / 2
        m = OFF_BOARD_MARGIN_M
        return abs(x) > hx + m or abs(y) > hy + m or z < -m

    def _info(self, success: bool, off_board: bool) -> dict[str, Any]:
        info = {
            InfoKeys.STEP: self.step_count,
            InfoKeys.MAZE: self.maze.name,
            InfoKeys.BALL_POS_M: self.ball_pos_m.copy(),
            InfoKeys.PATH_DIST_M: self.path_dist_m,
            InfoKeys.TILT_TARGET_RAD: self.tilt_target_rad.copy(),
            InfoKeys.IS_SUCCESS: success,
            InfoKeys.BALL_OFF_BOARD: off_board,
        }
        if self.episode_params is not None:
            info[InfoKeys.RANDOMIZATION] = self.episode_params.to_dict()
        return info


def _as_maze(maze: Maze | str | Path | None) -> Maze:
    if maze is None:
        return load_maze(DEFAULT_MAZE_YAML)
    if isinstance(maze, (str, Path)):
        return load_maze(maze)
    return maze
