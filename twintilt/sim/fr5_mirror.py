"""학습 환경의 판 자세와 공 위치를 FR5 두 팔 모델에 그대로 옮긴다 (mj_forward만, 물리 계산 없음)."""

from __future__ import annotations

import mujoco
import numpy as np

from twintilt.sim.fr5_ik import solve_ik, tilted_targets
from twintilt.sim.fr5_model import ARMS, build_dual_spec
from twintilt.sim.maze_model import BOARD_BODY, Maze
from twintilt.sim.mirror_theme import add_theme_assets, apply_theme


def build_mirror_model(maze: Maze) -> mujoco.MjModel:
    """두 팔 모델에 화면용 공(mocap)·출구 표시·대시보드 색을 더한다."""
    spec = build_dual_spec(maze)
    spec.body(BOARD_BODY).add_geom(
        name="exit_marker",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[maze.exit_radius_m, 0.0005, 0],
        pos=[maze.exit_m[0], maze.exit_m[1], 0.0005],
        contype=0,
        conaffinity=0,
    )
    spec.worldbody.add_body(name="ball", mocap=True).add_geom(
        name="ball",
        size=[maze.ball_radius_m, 0, 0],
        contype=0,
        conaffinity=0,
    )
    add_theme_assets(spec)
    model = spec.compile()
    apply_theme(model)
    return model


class DualArmMirror:
    """판 회전과 공의 판 좌표를 받아 두 팔·판·공의 자세를 만든다."""

    def __init__(self, maze: Maze) -> None:
        self.model = build_mirror_model(maze)
        self.data = mujoco.MjData(self.model)
        self._home = mujoco.MjData(self.model)
        for data in (self.data, self._home):
            mujoco.mj_resetDataKeyframe(self.model, data, self.model.key("home").id)
            mujoco.mj_forward(self.model, data)
        self._board_qadr = self.model.joint("board_free").qposadr[0]
        self.pivot = self._home.body(BOARD_BODY).xpos.copy()

    def update(
        self, rot: np.ndarray, ball_board_m: tuple[float, float, float]
    ) -> dict[str, np.ndarray]:
        """자세를 갱신한다. 반환: 팔 → 관절각 J1~J6 [rad]."""
        targets = tilted_targets(self.model, self._home, rot)
        joints = {
            arm: solve_ik(self.model, self.data, arm, *targets[arm]) for arm in ARMS
        }
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.asarray(rot, dtype=float).reshape(9))
        adr = self._board_qadr
        self.data.qpos[adr : adr + 3] = self.pivot
        self.data.qpos[adr + 3 : adr + 7] = quat
        self.data.mocap_pos[0] = self.pivot + rot @ np.asarray(ball_board_m)
        mujoco.mj_forward(self.model, self.data)
        return joints
