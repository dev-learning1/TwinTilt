"""병렬 환경. 지금은 같은 프로세스에서 순서대로 돈다.

나중에 subprocess 버전을 만들면 VecEnv를 따르면 된다.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from twintilt.envs.env_multi import AGENTS, MazeTiltMultiEnv


@dataclass
class VecStep:
    """환경 N개의 한 스텝 결과. 끝난 환경의 obs·state는 reset한 뒤의 값이다."""

    obs: np.ndarray  # (N, 에이전트, 11) float32
    state: np.ndarray  # (N, 15) float32
    final_obs: np.ndarray  # (N, 에이전트, 11) reset 전 값. 안 끝난 환경은 obs와 같다
    final_state: np.ndarray  # (N, 15)
    rewards: np.ndarray  # (N,) 팀 보상
    terminated: np.ndarray  # (N,) bool
    truncated: np.ndarray  # (N,) bool
    # 환경마다 (infos, terminations, truncations) — 에이전트 → 값 dict
    results: list[tuple[dict, dict, dict]]


class VecEnv(Protocol):
    n_envs: int

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        """(obs (N, 에이전트, 11), state (N, 15))."""
        ...

    def step(self, actions: np.ndarray) -> VecStep:
        """actions (N, 에이전트, 2). [-1, 1]로 잘라서 환경에 넘긴다."""
        ...

    def close(self) -> None: ...


def stack_obs(obs: dict[str, np.ndarray]) -> np.ndarray:
    """에이전트 → (11,) dict를 (에이전트, 11)로."""
    return np.stack([obs[a] for a in AGENTS])


class SerialVecEnv:
    """환경 i의 시드는 base_seed + i."""

    def __init__(
        self,
        env_fn: Callable[[], MazeTiltMultiEnv],
        n_envs: int,
        base_seed: int = 0,
    ) -> None:
        self.n_envs = n_envs
        self.base_seed = base_seed
        self.envs = [env_fn() for _ in range(n_envs)]

    def reset(self, reseed: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """reseed=False면 지금 난수 상태를 이어 쓴다 (이어서 학습)."""
        obs = [
            stack_obs(env.reset(seed=self.base_seed + i if reseed else None)[0])
            for i, env in enumerate(self.envs)
        ]
        return np.stack(obs), np.stack([env.state() for env in self.envs])

    def step(self, actions: np.ndarray) -> VecStep:
        actions = np.clip(actions, -1.0, 1.0)
        obs, states, final_obs, final_states = [], [], [], []
        rewards, terminated, truncated, results = [], [], [], []
        for env, action in zip(self.envs, actions):
            o, r, term, trunc, infos = env.step(dict(zip(AGENTS, action)))
            agent = AGENTS[0]  # 보상과 종료는 두 에이전트가 같다
            last_obs, last_state = stack_obs(o), env.state()
            final_obs.append(last_obs)
            final_states.append(last_state)
            if term[agent] or trunc[agent]:
                last_obs, last_state = stack_obs(env.reset()[0]), env.state()
            obs.append(last_obs)
            states.append(last_state)
            rewards.append(r[agent])
            terminated.append(term[agent])
            truncated.append(trunc[agent])
            results.append((infos, term, trunc))
        return VecStep(
            np.stack(obs),
            np.stack(states),
            np.stack(final_obs),
            np.stack(final_states),
            np.array(rewards, np.float32),
            np.array(terminated, bool),
            np.array(truncated, bool),
            results,
        )

    def close(self) -> None:
        for env in self.envs:
            env.close()

    def set_level(self, level_index: int) -> None:
        """모든 환경의 커리큘럼 레벨을 바꾼다 (CurriculumMultiEnv). 다음 reset부터 적용된다."""
        for env in self.envs:
            env.set_level(level_index)

    def rng_states(self) -> list[Any]:
        """환경별 난수 상태 (체크포인트용). 커리큘럼 환경은 미로 고르기 난수도 담는다."""
        return [
            env.rng_state()
            if hasattr(env, "rng_state")
            else env._rng.bit_generator.state
            for env in self.envs
        ]

    def set_rng_states(self, states: list[Any]) -> None:
        for env, state in zip(self.envs, states):
            if hasattr(env, "set_rng_state"):
                env.set_rng_state(state)
            else:
                env._rng.bit_generator.state = state
