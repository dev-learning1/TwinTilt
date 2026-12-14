"""단일 정책 결정적 평가. 지표와 결과 형식은 MAPPO 평가(twintilt.rl.mappo.evaluate)와 같다."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from twintilt.envs.env_single import MazeTiltSingleEnv
from twintilt.rl.logger import EpisodeStats, RecentMean, Tags
from twintilt.rl.mappo.evaluate import EvalResult


class Predictor(Protocol):
    """SB3 모델처럼 predict(obs, deterministic=)로 행동을 내는 것."""

    def predict(
        self, observation: np.ndarray, deterministic: bool = ...
    ) -> tuple[np.ndarray, Any]: ...


def evaluate(
    model: Predictor,
    env: MazeTiltSingleEnv,
    episodes: int,
    seed: int,
) -> EvalResult:
    """같은 seed면 같은 출발 위치들로 평가한다."""
    success = RecentMean(episodes)
    time_sec = RecentMean(episodes)
    reward = RecentMean(episodes)
    tilt_change = RecentMean(episodes)
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed if episode == 0 else None)
        stats = EpisodeStats()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            stats.add(info)
            done = terminated or truncated
        success.add(stats.success)
        reward.add(stats.reward_total)
        tilt_change.add(stats.summary()[Tags.ENV_TILT_CHANGE_MEAN_DEG])
        if stats.success:
            time_sec.add(stats.length * env.unwrapped.core.control_period_sec)
    return EvalResult(
        episodes, success.mean, time_sec.mean, reward.mean, tilt_change.mean
    )
