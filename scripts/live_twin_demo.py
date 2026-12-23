"""로봇 없이 라이브 트윈을 시험한다: 판을 잡고, 들고, 기울이고, 내려놓는 신호를 되풀이해 보낸다.

    python scripts/live_twin_demo.py            # 대시보드의 라이브 트윈을 연 채로 실행한다
    python scripts/live_twin_demo.py --no-imu   # IMU 없이 관절각만 보낸다

모든 값은 지어낸 것이다. 실물 로봇에는 연결하지 않는다.
"""

from __future__ import annotations

import argparse
import json
import socket
import time

import numpy as np
import twintilt_core

from twintilt.sim.fr5_mirror import REAL_LEVEL_JOINTS_DEG
from twintilt.sim.live_twin import LIVE_PORT

PERIOD = 0.03
HOVER_M, LIFT_M, OPEN_PCT, GRIPPED_PCT = 0.08, 0.05, 100.0, 87.0
CYCLE_SEC = 22.0


def _ramp(t: float, start: float, end: float) -> float:
    """start 초에 0, end 초에 1. 부드럽게 바뀐다."""
    x = float(np.clip((t - start) / (end - start), 0.0, 1.0))
    return x * x * (3 - 2 * x)


class Demo:
    """한 바퀴(CYCLE_SEC): 내려감 → 잡음 → 듦 → 공을 올리고 기울임 → 내려놓음 → 물러남."""

    def __init__(self, imu: bool = True) -> None:
        self.imu = imu
        self._seed = np.radians(REAL_LEVEL_JOINTS_DEG)

    def joints_rad(self, height_m: float, tilt_rad: np.ndarray) -> np.ndarray:
        """받침에서 height_m 올라간 두 손의 관절각."""
        config = twintilt_core.IkControllerConfig.real()
        config.board_pivot_m = config.board_pivot_m + [0.0, 0.0, height_m]
        status, joints = twintilt_core.IkController(config).solve(tilt_rad, self._seed)
        if status != "ok":
            raise ValueError(f"IK 실패 ({status})")
        self._seed = joints
        return joints

    def message(self, t: float) -> dict:
        t = float(t) % CYCLE_SEC
        hover = HOVER_M * (1 - _ramp(t, 0, 2) + _ramp(t, 19.5, 21.5))
        lift = LIFT_M * (_ramp(t, 4, 6) - _ramp(t, 16, 18))
        grip = _ramp(t, 2, 3) - _ramp(t, 18.5, 19.5)
        running = 7 <= t < 15
        swing = np.sin(np.pi * (t - 7) / 8) if running else 0.0
        tilt = np.radians(
            [5 * swing * np.sin(2 * (t - 7)), 4 * swing * np.cos(3 * (t - 7))]
        )
        ball = None
        if running:
            angle = 0.8 * (t - 7)
            ball = {
                "x": 60 * np.cos(angle),
                "y": 60 * np.sin(angle),
                "vx": -48 * np.sin(angle),
                "vy": 48 * np.cos(angle),
            }
        holding = 3 <= t < 18.5
        return {
            "source": "demo (가짜 신호)",
            "joints_deg": np.degrees(self.joints_rad(hover + lift, tilt)).tolist(),
            "gripper_pct": [OPEN_PCT + (GRIPPED_PCT - OPEN_PCT) * grip] * 2,
            "holding": [holding, holding],
            "tilt_deg": np.degrees(tilt).tolist() if self.imu and holding else None,
            "ball": ball,
            "episode_sec": t - 7 if running else None,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=LIVE_PORT)
    parser.add_argument("--no-imu", action="store_true")
    parser.add_argument(
        "--at", type=float, help="이 시각[초]의 모습에서 멈춰 있는다 (화면 확인용)"
    )
    args = parser.parse_args()
    demo = Demo(imu=not args.no_imu)
    start = time.monotonic()
    if args.at is not None:  # 잡는 순간을 거쳐야 하므로 처음부터 빠르게 지나간다
        times = iter(np.arange(0.0, args.at, 5 * PERIOD))
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        while True:
            now = time.monotonic() - start
            t = now if args.at is None else next(times, args.at)
            body = json.dumps(demo.message(t)).encode()
            sender.sendto(body, ("127.0.0.1", args.port))
            time.sleep(PERIOD)


if __name__ == "__main__":
    main()
