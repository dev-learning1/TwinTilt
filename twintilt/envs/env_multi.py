"""멀티에이전트 환경 (PettingZoo ParallelEnv) — MAPPO용 (docs/obs_spec.md 3.3·4절).

- 에이전트: `arm_l`(왼쪽 손잡이), `arm_r`(오른쪽 손잡이)
- 행동: 팔마다 `Box(-1, 1, (2,))` = (자기 손잡이 높이 변화, 자기 손목 회전 변화)
- 관측: 두 에이전트 모두 같은 11차원
- 보상: 같은 팀 보상 (`reward.py`)
- 중앙 critic 입력 `state()`: 관측 11차원 + 두 팔의 직전 행동 4차원 = 15차원

시뮬레이션·관측·보상·종료 판정은 단일 환경과 같은 `MazeTiltCore`가 한다. 이 파일은 두 팔의 행동을
(arm_l, arm_r) 순서의 4차원으로 합치고 PettingZoo 형식으로 바꾸기만 한다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from twintilt.envs.core import MazeTiltCore
from twintilt.envs.reward import RewardConfig
from twintilt.sim.maze_model import Maze

AGENTS = ("arm_l", "arm_r")
OBS_DIM = 11
ACTION_DIM_PER_AGENT = 2
STATE_DIM = OBS_DIM + ACTION_DIM_PER_AGENT * len(AGENTS)


class MazeTiltMultiEnv(ParallelEnv):
    """두 팔이 각자 행동을 내는 미로판 환경.

    reset options:
        maze: 바꿀 미로(Maze 또는 yaml 경로). 커리큘럼 스케줄러가 넘긴다.
        start_m: (2,) 출발점 [m]. 없으면 미로의 start_m.
    """

    metadata: ClassVar[dict[str, Any]] = {
        "name": "twintilt_multi_v0",
        "render_modes": ["rgb_array"],
        "render_fps": 20,
    }

    def __init__(
        self,
        maze: Maze | str | Path | None = None,
        env_config: dict[str, Any] | str | Path | None = None,
        reward_config: RewardConfig | str | Path | None = None,
        render_mode: str | None = None,
    ) -> None:
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"지원하지 않는 render_mode: {render_mode}")
        self.core = MazeTiltCore(maze, env_config, reward_config)
        self.render_mode = render_mode
        self.possible_agents = list(AGENTS)
        self.agents: list[str] = []
        self.state_space = spaces.Box(-1.0, 1.0, (STATE_DIM,), np.float32)
        # PettingZoo는 같은 에이전트에 항상 같은 공간 객체를 돌려주기를 요구한다
        self._observation_spaces = {
            a: spaces.Box(-1.0, 1.0, (OBS_DIM,), np.float32) for a in AGENTS
        }
        self._action_spaces = {
            a: spaces.Box(-1.0, 1.0, (ACTION_DIM_PER_AGENT,), np.float32)
            for a in AGENTS
        }
        self._rng = np.random.default_rng()
        self._obs = np.zeros(OBS_DIM, np.float32)
        self._last_action = np.zeros(ACTION_DIM_PER_AGENT * len(AGENTS), np.float32)
        self._renderer = None
        self._renderer_model = None

    def observation_space(self, agent: str) -> spaces.Box:
        return self._observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.Box:
        return self._action_spaces[agent]

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        options = options or {}
        obs, info = self.core.reset(
            self._rng, maze=options.get("maze"), start_m=options.get("start_m")
        )
        self.agents = list(self.possible_agents)
        self._obs = obs
        self._last_action[:] = 0.0
        if self._renderer is not None and self._renderer_model is not self.core.model:
            self._close_renderer()
        return self._per_agent_obs(self.agents), {a: dict(info) for a in self.agents}

    def step(self, actions: dict[str, np.ndarray]):
        if not self.agents:
            raise RuntimeError("에피소드가 끝났습니다. reset()을 먼저 부르세요")
        missing = set(self.agents) - set(actions)
        if missing:
            raise ValueError(f"행동이 빠진 에이전트: {sorted(missing)}")
        # 순서는 항상 (arm_l, arm_r), 각 팔 안에서는 (높이, 손목) (obs_spec 4절)
        joint = np.concatenate(
            [
                np.asarray(actions[a], dtype=float).reshape(ACTION_DIM_PER_AGENT)
                for a in AGENTS
            ]
        )
        result = self.core.step(joint)
        self._obs = result.obs
        self._last_action = np.clip(joint, -1.0, 1.0).astype(np.float32)

        agents = self.agents
        reward = float(result.reward.total)
        observations = self._per_agent_obs(agents)
        rewards = {a: reward for a in agents}
        terminations = {a: result.terminated for a in agents}
        truncations = {a: result.truncated for a in agents}
        infos = {a: dict(result.info) for a in agents}
        if result.terminated or result.truncated:
            self.agents = []
        return observations, rewards, terminations, truncations, infos

    def state(self) -> np.ndarray:
        """중앙 critic 입력 (15,) float32 = 관측 11 + 직전 행동 (arm_l 2, arm_r 2) (obs_spec 3.3절)."""
        return np.concatenate([self._obs, self._last_action]).astype(np.float32)

    def render(self) -> np.ndarray | None:
        """천장 카메라(`top`) 영상 (H, W, 3) uint8. OpenGL(EGL·OSMesa)이 필요하다."""
        if self.render_mode is None:
            return None
        import mujoco

        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.core.model, 480, 480)
            self._renderer_model = self.core.model
        self._renderer.update_scene(self.core.data, camera="top")
        return self._renderer.render()

    def close(self) -> None:
        self._close_renderer()

    def _per_agent_obs(self, agents: list[str]) -> dict[str, np.ndarray]:
        # 두 에이전트가 같은 관측을 받는다. 한쪽을 고쳐도 다른 쪽이 바뀌지 않게 복사한다
        return {a: self._obs.copy() for a in agents}

    def _close_renderer(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
            self._renderer_model = None
