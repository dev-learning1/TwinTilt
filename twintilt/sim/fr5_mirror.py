"""학습 환경의 판 자세와 공 위치를 FR5 두 팔 모델에 그대로 옮긴다 (mj_forward만, 물리 계산 없음)."""

from __future__ import annotations

import mujoco
import numpy as np
import twintilt_core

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


def _pose(position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """(4,4) 동차 변환 행렬."""
    pose = np.eye(4)
    pose[:3, :3] = rotation.reshape(3, 3)
    pose[:3, 3] = position
    return pose


def ik_config_from_model(model: mujoco.MjModel) -> twintilt_core.IkControllerConfig:
    """모델의 팔 배치와 손잡이 위치를 C++ IK 설정으로 옮긴다 (손잡이 위치는 판 크기를 따른다)."""
    home = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, home, model.key("home").id)
    mujoco.mj_forward(model, home)
    board = home.body(BOARD_BODY)
    board_pose = _pose(board.xpos, board.xmat)
    config = twintilt_core.IkControllerConfig()
    config.board_pivot_m = board.xpos.copy()
    for index, (arm, side) in enumerate(zip(ARMS, ("l", "r"), strict=True)):
        base = home.body(f"{arm}_base_link")
        grip = home.site(f"grip_{side}")
        config.set_arm(
            index,
            _pose(base.xpos, base.xmat),
            np.linalg.inv(board_pose) @ _pose(grip.xpos, grip.xmat),
        )
    return config


class DualArmMirror:
    """판 기울기와 공의 판 좌표를 받아 두 팔·판·공의 자세를 만든다."""

    def __init__(self, maze: Maze) -> None:
        self.model = build_mirror_model(maze)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        mujoco.mj_forward(self.model, self.data)
        self._ik = twintilt_core.IkController(ik_config_from_model(self.model))
        joint_ids = [
            [self.model.joint(f"{arm}_j{i}").id for i in range(1, 7)] for arm in ARMS
        ]
        self._joint_qadr = self.model.jnt_qposadr[joint_ids]
        self._board_qadr = self.model.joint("board_free").qposadr[0]
        self.pivot = self.data.body(BOARD_BODY).xpos.copy()

    def update(
        self, tilt_rad: np.ndarray, ball_board_m: tuple[float, float, float]
    ) -> dict[str, np.ndarray]:
        """자세를 갱신한다. 반환: 팔 → 관절각 J1~J6 [rad].

        Raises:
            ValueError: IK가 풀리지 않을 때.
        """
        status, joints = self._ik.solve(tilt_rad, self.data.qpos[self._joint_qadr])
        if status != "ok":
            raise ValueError(f"IK 실패 ({status}): tilt={np.degrees(tilt_rad)}°")
        self.data.qpos[self._joint_qadr] = joints
        rot = twintilt_core.board_rotation(tilt_rad)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rot.reshape(9))
        adr = self._board_qadr
        self.data.qpos[adr : adr + 3] = self.pivot
        self.data.qpos[adr + 3 : adr + 7] = quat
        self.data.mocap_pos[0] = self.pivot + rot @ np.asarray(ball_board_m)
        mujoco.mj_forward(self.model, self.data)
        return dict(zip(ARMS, joints, strict=True))
