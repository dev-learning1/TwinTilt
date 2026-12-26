"""출구 구멍으로 빠지는 공의 모습 (실물 화면의 표시용)."""

from __future__ import annotations

import math

import numpy as np

from twintilt.sim.maze_model import Maze


class ExitDrop:
    """카메라는 판 위의 위치만 알려 주므로, 공이 빠졌는지는 run_real의 성공 판정과 같은 기준으로 정한다.

    출구 원 안에 0.2초 머물거나, 출구 근처에서 공이 안 보이게 되면 빠진 것이다.
    """

    HOLD_SEC = 0.2
    LOST_MARGIN_M = 0.010
    FALL_SEC = 0.4  # 눈으로 볼 수 있게 실제보다 천천히 떨어뜨린다
    FALL_M = 0.10
    MAX_GAP_SEC = 0.5  # 시각이 이보다 건너뛰거나 되돌아가면 처음부터 본다

    def __init__(self, maze: Maze) -> None:
        self._exit = np.array(maze.exit_m)
        self._radius = maze.exit_radius_m
        self._height = maze.ball_radius_m
        self._t = -math.inf
        self._reset()

    def _reset(self) -> None:
        self._inside_since: float | None = None
        self._fell_at: float | None = None
        self._last_distance = math.inf

    @property
    def dropped(self) -> bool:
        return self._fell_at is not None

    def update(self, t: float, ball_m: np.ndarray | None) -> np.ndarray | None:
        """
        Args:
            ball_m: 판 좌표 (2,) [m]. 안 보이면 None.

        Returns:
            공을 그릴 판 좌표 (3,) [m]. 그리지 않으면 None.
        """
        if not 0 <= t - self._t <= self.MAX_GAP_SEC:
            self._reset()
        self._t = t
        distance = math.inf
        if ball_m is not None:
            distance = float(np.linalg.norm(ball_m - self._exit))
            if self.dropped and distance > 2 * self._radius:
                self._reset()  # 공을 다시 놓았다
        if not self.dropped:
            self._watch(t, ball_m is not None, distance)
        if self._fell_at is None:
            return None if ball_m is None else np.array([*ball_m, self._height])
        progress = (t - self._fell_at) / self.FALL_SEC
        if progress >= 1:
            return None
        return np.array([*self._exit, self._height - self.FALL_M * progress**2])

    def _watch(self, t: float, seen: bool, distance: float) -> None:
        if not seen:
            if self._last_distance <= self._radius + self.LOST_MARGIN_M:
                self._fell_at = t
            return
        self._last_distance = distance
        if distance > self._radius:
            self._inside_since = None
        elif self._inside_since is None:
            self._inside_since = t
        elif t - self._inside_since >= self.HOLD_SEC:
            self._fell_at = t
