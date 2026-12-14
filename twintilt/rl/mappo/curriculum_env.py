"""MAPPO용 커리큘럼 환경 래퍼 (PettingZoo). PPO의 `CurriculumEnv`와 같은 규칙을 쓴다."""

from __future__ import annotations

from typing import Any

import numpy as np

from twintilt.envs.env_multi import MazeTiltMultiEnv
from twintilt.rl.curriculum import LEVEL_KEY, CurriculumConfig, LevelPicker


class CurriculumMultiEnv:
    """reset마다 커리큘럼 레벨의 미로를 골라 `MazeTiltMultiEnv`에 넘기고,
    info에 그 에피소드의 레벨 번호(`LEVEL_KEY`)를 남긴다.

    학습 루프와 평가가 쓰는 것(reset, step, state, agents, core, close)만 넘겨준다.
    reset options에 "maze"가 있으면 그 미로를 그대로 쓴다.
    """

    def __init__(
        self,
        env: MazeTiltMultiEnv,
        config: CurriculumConfig,
        level_index: int = 0,
        eval: bool = False,
    ) -> None:
        self.env = env
        self.config = config
        self.picker = LevelPicker(config, level_index, eval)

    @property
    def agents(self) -> list[str]:
        return self.env.agents

    @property
    def core(self):
        return self.env.core

    @property
    def level_index(self) -> int:
        return self.picker.level_index

    def set_level(self, level_index: int) -> None:
        """다음 reset부터 쓸 레벨."""
        self.picker.set_level(level_index)

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
        if seed is not None:
            self.picker.reseed(seed)
        options = dict(options or {})
        if "maze" not in options:
            options["maze"] = self.picker.next_maze()
        obs, infos = self.env.reset(seed=seed, options=options)
        return obs, self._tag(infos)

    def step(self, actions: dict[str, np.ndarray]):
        obs, rewards, terminations, truncations, infos = self.env.step(actions)
        return obs, rewards, terminations, truncations, self._tag(infos)

    def state(self) -> np.ndarray:
        return self.env.state()

    def close(self) -> None:
        self.env.close()

    def rng_state(self) -> dict[str, Any]:
        """체크포인트용: 출발 노이즈와 미로 고르기의 난수 상태."""
        return {
            "env": self.env._rng.bit_generator.state,
            "picker": self.picker.rng.bit_generator.state,
        }

    def set_rng_state(self, state: dict[str, Any]) -> None:
        self.env._rng.bit_generator.state = state["env"]
        self.picker.rng.bit_generator.state = state["picker"]

    def _tag(self, infos: dict[str, dict]) -> dict[str, dict]:
        for info in infos.values():
            info[LEVEL_KEY] = self.picker.episode_level
        return infos
