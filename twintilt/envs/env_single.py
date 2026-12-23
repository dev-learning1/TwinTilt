"""단일 에이전트 환경 (Gymnasium) — 단일 정책 PPO용 (docs/obs_spec.md 3·4절).

- 행동: `Box(-1, 1, (4,))` = (arm_l 높이, arm_l 손목, arm_r 높이, arm_r 손목). 정책 하나가 두 팔을 함께 낸다
- 관측: 11차원 (obs_spec 3절)
- 보상: `reward.py`의 합계 (obs_spec 7절). 항목별 값은 info["reward_terms"]

시뮬레이션·관측·보상·종료 판정은 멀티 환경과 같은 `MazeTiltCore`가 한다. 이 파일은 Gymnasium 형식으로
바꾸기만 한다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
import twintilt_core
from gymnasium import spaces

from twintilt.envs.core import MazeTiltCore
from twintilt.envs.randomize import RandomizationConfig
from twintilt.envs.reward import RewardConfig
from twintilt.sim.maze_model import Maze

OBS_DIM = twintilt_core.OBS_DIM
ACTION_DIM = 4


class MazeTiltSingleEnv(gym.Env):
    """정책 하나가 두 팔의 행동 4차원을 내는 미로판 환경.

    reset options:
        maze: 바꿀 미로(Maze 또는 yaml 경로). 커리큘럼 스케줄러가 넘긴다.
        start_m: (2,) 출발점 [m]. 없으면 미로의 start_m.
    """

    metadata: ClassVar[dict[str, Any]] = {
        "render_modes": ["rgb_array"],
        "render_fps": 20,
    }

    def __init__(
        self,
        maze: Maze | str | Path | None = None,
        env_config: dict[str, Any] | str | Path | None = None,
        reward_config: RewardConfig | str | Path | None = None,
        render_mode: str | None = None,
        randomize: RandomizationConfig | dict[str, Any] | str | Path | None = None,
    ) -> None:
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"지원하지 않는 render_mode: {render_mode}")
        self.core = MazeTiltCore(maze, env_config, reward_config, randomize)
        self.render_mode = render_mode
        self.observation_space = spaces.Box(-1.0, 1.0, (OBS_DIM,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (ACTION_DIM,), np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)  # self.np_random을 시드로 다시 만든다
        options = options or {}
        return self.core.reset(
            self.np_random, maze=options.get("maze"), start_m=options.get("start_m")
        )

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        result = self.core.step(np.asarray(action, dtype=float).reshape(ACTION_DIM))
        return (
            result.obs,
            float(result.reward.total),
            result.terminated,
            result.truncated,
            result.info,
        )

    def render(self) -> np.ndarray | None:
        """천장 카메라 영상 (MazeTiltCore.render_rgb). render_mode가 없으면 None."""
        if self.render_mode is None:
            return None
        return self.core.render_rgb()

    def close(self) -> None:
        self.core.close()
