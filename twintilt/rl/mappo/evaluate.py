"""결정적 정책 평가 (README 평가 지표).

지표는 학습 기록과 같은 EpisodeStats로 계산한다.
- 성공률: 에피소드 중 출구에 도달한 비율
- 평균 도달 시간: 성공한 에피소드의 시간 평균 [s] (성공이 없으면 nan)
- 움직임 부드러움: 스텝당 평균 기울기 변화량 [deg]
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from twintilt.envs.env_multi import AGENTS, MazeTiltMultiEnv
from twintilt.rl.logger import EpisodeStats, RecentMean, Tags
from twintilt.rl.mappo.policy import MultiAgentPolicy


@dataclass(frozen=True)
class EvalResult:
    episodes: int
    success_rate: float
    mean_time_sec: float
    mean_reward: float
    tilt_change_mean_deg: float
    # 앞 단계들의 성공률 중 가장 낮은 값 (앞 단계를 평가하지 않았으면 nan)
    prior_min_success: float = math.nan
    # 앞 단계 조건을 채웠는지. 이전 체크포인트에는 이 값이 없어 True로 읽는다
    qualified: bool = True

    def is_better_than(self, other: EvalResult | None) -> bool:
        """앞 단계 조건을 채운 쪽이 먼저, 같으면 성공률이 높거나,
        같으면 평균 도달 시간이 짧거나, 성공이 없으면 총보상이 크면 True."""
        if other is None:
            return True
        return self._key() > other._key()

    def _key(self) -> tuple[bool, float, float]:
        if math.isnan(self.mean_time_sec):
            return (self.qualified, self.success_rate, self.mean_reward)
        return (self.qualified, self.success_rate, -self.mean_time_sec)


def evaluate(
    policy: MultiAgentPolicy,
    env: MazeTiltMultiEnv,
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
        while env.agents:
            actions, _ = policy.act(obs, deterministic=True)
            obs, _, _, _, infos = env.step(actions)
            stats.add(infos[AGENTS[0]])
        success.add(stats.success)
        reward.add(stats.reward_total)
        tilt_change.add(stats.summary()[Tags.ENV_TILT_CHANGE_MEAN_DEG])
        if stats.success:
            time_sec.add(stats.length * env.core.control_period_sec)
    return EvalResult(
        episodes, success.mean, time_sec.mean, reward.mean, tilt_change.mean
    )
