"""중앙 critic 입력 전략 (B의 개선 실험).

새 방식은 CriticInput을 만들어 CRITIC_INPUTS에 등록하면 된다. 학습 루프는 고치지 않는다.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from twintilt.envs.env_multi import OBS_DIM, STATE_DIM


class CriticInput(Protocol):
    """환경 N개의 관측과 state에서 critic 입력을 만든다."""

    dim: int

    def __call__(self, obs: np.ndarray, state: np.ndarray) -> np.ndarray:
        """
        Args:
            obs: (N, 에이전트, 11) 에이전트 관측.
            state: (N, 15) env.state().

        Returns:
            (N, dim) float32
        """
        ...


class StateInput:
    """env.state() 15차원 = 관측 11 + 두 팔의 직전 행동 4 (obs_spec 3.3절)."""

    dim = STATE_DIM

    def __call__(self, obs: np.ndarray, state: np.ndarray) -> np.ndarray:
        return state


class ObsInput:
    """관측 11차원만. 두 에이전트의 관측은 같으므로 첫 에이전트 것을 쓴다."""

    dim = OBS_DIM

    def __call__(self, obs: np.ndarray, state: np.ndarray) -> np.ndarray:
        return obs[:, 0]


CRITIC_INPUTS: dict[str, type] = {"state": StateInput, "obs": ObsInput}


def make_critic_input(name: str) -> CriticInput:
    if name not in CRITIC_INPUTS:
        raise ValueError(f"알 수 없는 critic 입력: {name!r}")
    return CRITIC_INPUTS[name]()
