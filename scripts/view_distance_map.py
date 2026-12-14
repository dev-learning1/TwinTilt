"""MuJoCo에서 거리맵 방향만으로 공을 굴려 보는 확인용 스크립트. 학습한 정책이 아니다.

    python scripts/view_distance_map.py              # 화면으로 보기 (창을 닫으면 끝)
    python scripts/view_distance_map.py --headless   # 화면 없이 성공 여부만 출력

제어: 원하는 속도 = speed × waypoint_dir, 판 기울기 = gain × (원하는 속도 − 공 속도).
파란 화살표가 거리맵의 waypoint_dir이다.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import mujoco
import numpy as np

from twintilt.envs.obs import load_env_config
from twintilt.sim.distance_map import make_distance_map
from twintilt.sim.maze_gen import REAL_MAZE
from twintilt.sim.maze_model import (
    REPO_ROOT,
    ball_pos_board_m,
    build_model,
    load_maze,
    reset_ball,
)

TIME_LIMIT_SEC = 60.0  # 에피소드 제한 (obs_spec 5절)
MAX_TILT_STEP_RAD = math.radians(1.0)  # 한 스텝 기울기 변화 한계 (obs_spec 4절)


class Follower:
    """제어 주기마다 거리맵을 조회해 판 목표 기울기를 정한다."""

    def __init__(self, maze, args: argparse.Namespace):
        self.maze = maze
        self.args = args
        self.period_sec = load_env_config(REPO_ROOT / "configs" / "env.yaml")[
            "control_period_sec"
        ]
        self.distance_map = make_distance_map(maze)
        self.model = build_model(maze)
        self.data = mujoco.MjData(self.model)
        self.substeps = round(self.period_sec / self.model.opt.timestep)
        self.reset()

    def reset(self) -> None:
        reset_ball(self.model, self.data, self.maze.start_m)
        self.prev_pos = np.array(self.maze.start_m)
        self.tilt = np.zeros(2)  # 목표 (pitch, roll) [rad]
        self.info = self.distance_map.query(self.maze.start_m)
        self.elapsed_sec = 0.0

    def step(self) -> None:
        pos = np.array(ball_pos_board_m(self.data)[:2])
        vel = (pos - self.prev_pos) / self.period_sec
        self.prev_pos = pos
        self.info = self.distance_map.query(pos)
        error = self.args.speed * self.info.waypoint_dir - vel
        max_tilt = math.radians(self.args.max_tilt_deg)
        target = np.clip(self.args.gain * error, -max_tilt, max_tilt)
        self.tilt += np.clip(target - self.tilt, -MAX_TILT_STEP_RAD, MAX_TILT_STEP_RAD)
        # pitch(+)는 +X로, roll(+)는 +Y로 구른다 (obs_spec 1절)
        self.data.actuator("pitch").ctrl = self.tilt[0]
        self.data.actuator("roll").ctrl = self.tilt[1]
        mujoco.mj_step(self.model, self.data, nstep=self.substeps)
        self.elapsed_sec += self.period_sec

    def reached_exit(self) -> bool:
        pos = ball_pos_board_m(self.data)[:2]
        return math.dist(pos, self.maze.exit_m) <= self.maze.exit_radius_m

    def result(self) -> str | None:
        """끝났으면 결과 문장, 아니면 None."""
        if self.reached_exit():
            return f"성공: {self.elapsed_sec:.1f}초"
        if self.elapsed_sec >= TIME_LIMIT_SEC:
            x, y = ball_pos_board_m(self.data)[:2]
            return (
                f"시간 초과: 공 위치 ({x:.3f}, {y:.3f}) m, "
                f"남은 거리 {self.info.path_dist_m:.3f} m"
            )
        return None


def draw_arrow(scene: mujoco.MjvScene, follower: Follower) -> None:
    """공 위에 waypoint_dir 화살표를 그린다 (판이 기울면 함께 기운다)."""
    site = follower.data.site("board_origin")
    rot = site.xmat.reshape(3, 3)
    start = follower.data.body("ball").xpos + rot @ [0.0, 0.0, 0.025]
    end = start + rot @ [*(0.05 * follower.info.waypoint_dir), 0.0]
    geom = scene.geoms[0]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_ARROW,
        np.zeros(3),
        np.zeros(3),
        np.zeros(9),
        np.array([0.1, 0.3, 1.0, 1.0], dtype=np.float32),
    )
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.004, start, end)
    scene.ngeom = 1


def run_viewer(follower: Follower) -> None:
    import mujoco.viewer

    with mujoco.viewer.launch_passive(follower.model, follower.data) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.0, 0.1]
        viewer.cam.distance = 0.7
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -70
        while viewer.is_running():
            started = time.monotonic()
            with viewer.lock():
                follower.step()
                draw_arrow(viewer.user_scn, follower)
            viewer.sync()
            message = follower.result()
            if message:
                print(message)
                time.sleep(1.5)
                with viewer.lock():
                    follower.reset()
            time.sleep(max(0.0, follower.period_sec - (time.monotonic() - started)))


def main() -> int:
    parser = argparse.ArgumentParser(description="거리맵을 MuJoCo에서 확인")
    parser.add_argument("--maze", type=Path, default=REAL_MAZE)
    parser.add_argument("--speed", type=float, default=0.05, help="원하는 속도 [m/s]")
    parser.add_argument("--gain", type=float, default=0.8, help="[rad / (m/s)]")
    parser.add_argument("--max-tilt-deg", type=float, default=4.0)
    parser.add_argument("--headless", action="store_true", help="화면 없이 실행")
    args = parser.parse_args()

    follower = Follower(load_maze(args.maze), args)
    if not args.headless:
        run_viewer(follower)
        return 0
    while (message := follower.result()) is None:
        follower.step()
    print(message)
    return 0 if follower.reached_exit() else 1


if __name__ == "__main__":
    raise SystemExit(main())
