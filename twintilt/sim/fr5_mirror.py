"""판 자세와 공 위치를 FR5 두 팔 모델에 그대로 옮긴다 (mj_forward만, 물리 계산 없음).

- DualArmMirror: 학습 환경의 판 기울기를 받고, 팔은 IK로 따라간다. 팔 배치는 모델 제안값이다.
- RealArmMirror: 실물에서 잰 관절각과 판 기울기를 그대로 그린다. 팔 배치는 실측값이다.
"""

from __future__ import annotations

import mujoco
import numpy as np
import twintilt_core

from twintilt.sim.fr5_model import ARMS, build_dual_spec
from twintilt.sim.maze_model import BOARD_BODY, Maze
from twintilt.sim.mirror_theme import add_theme_assets, apply_theme

# 실물 배치에서는 판이 베이스 밑면과 거의 같은 높이라, 바닥을 내리고 베이스 아래에 받침을 그린다 (표시용)
REAL_GROUND_DROP_M = 0.15


def build_mirror_model(
    maze: Maze, mounts: dict[str, np.ndarray] | None = None
) -> mujoco.MjModel:
    """두 팔 모델에 화면용 공(mocap)·출구 표시·대시보드 색을 더한다.

    mounts: 팔 → (4,4) 월드에서 본 베이스. 없으면 모델의 배치를 그대로 쓴다.
    """
    spec = build_dual_spec(maze)
    if mounts is not None:
        _move_arms(spec, mounts)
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


def _move_arms(spec: mujoco.MjSpec, mounts: dict[str, np.ndarray]) -> None:
    """두 팔을 mounts로 옮기고 바닥과 받침을 맞춘다."""
    ground_z = min(pose[2, 3] for pose in mounts.values()) - REAL_GROUND_DROP_M
    spec.geom("ground").pos = [0, 0, ground_z]
    for arm, pose in mounts.items():
        frame = spec.frame(f"{arm}_mount")
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, pose[:3, :3].reshape(9))
        frame.pos, frame.quat = pose[:3, 3], quat
        frame.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT  # xml의 euler를 끈다
        half_height = (pose[2, 3] - ground_z) / 2
        spec.worldbody.add_geom(
            name=f"pedestal_{arm}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.09, half_height, 0],
            pos=[pose[0, 3], pose[1, 3], ground_z + half_height],
            contype=0,
            conaffinity=0,
        )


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


class _Mirror:
    """두 팔·판·공의 자세를 모델에 넣는 공통 부분."""

    # 화면의 시점: 보는 점의 판 위 높이와 카메라 거리 [m]
    view_height_m = 0.05
    view_distance_m = 1.3

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, self.data, model.key("home").id)
        mujoco.mj_forward(model, self.data)
        joint_ids = [
            [model.joint(f"{arm}_j{i}").id for i in range(1, 7)] for arm in ARMS
        ]
        self._joint_qadr = model.jnt_qposadr[joint_ids]
        self._board_qadr = model.joint("board_free").qposadr[0]
        self.pivot = self.data.body(BOARD_BODY).xpos.copy()

    def _place(
        self,
        joints_rad: np.ndarray,
        position: np.ndarray,
        rotation: np.ndarray,
        ball_board_m: tuple[float, float, float],
    ) -> None:
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rotation.reshape(9))
        adr = self._board_qadr
        self.data.qpos[self._joint_qadr] = joints_rad
        self.data.qpos[adr : adr + 3] = position
        self.data.qpos[adr + 3 : adr + 7] = quat
        self.data.mocap_pos[0] = position + rotation @ np.asarray(ball_board_m)
        mujoco.mj_forward(self.model, self.data)


class DualArmMirror(_Mirror):
    """판 기울기와 공의 판 좌표를 받아 두 팔·판·공의 자세를 만든다."""

    def __init__(self, maze: Maze) -> None:
        super().__init__(build_mirror_model(maze))
        self._ik = twintilt_core.IkController(ik_config_from_model(self.model))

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
        rotation = twintilt_core.board_rotation(tilt_rad)
        self._place(joints, self.pivot, rotation, ball_board_m)
        return dict(zip(ARMS, joints, strict=True))


# 2026-12-23 기록(start-check)의 수평 자세 [deg]. 실측 배치의 IK를 풀 때 시작값으로만 쓴다
REAL_LEVEL_JOINTS_DEG = (
    (17.3, -101.7, -125.7, -42.3, 90.1, 17.8),
    (-10.9, -75.7, 122.7, -139.6, -87.5, -13.0),
)


def real_mounts(maze: Maze) -> dict[str, np.ndarray]:
    """실측 배치(IkControllerConfig.real)의 두 베이스 자세. 팔 → (4,4).

    바인딩에 베이스 값이 없어, 수평일 때의 손 자세와 순기구학에서 거꾸로 구한다.

    Raises:
        ValueError: IK가 풀리지 않을 때.
    """
    model = build_mirror_model(maze)
    home = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, home, model.key("home").id)
    mujoco.mj_forward(model, home)
    ik = twintilt_core.IkController(twintilt_core.IkControllerConfig.real())
    status, joints = ik.solve(np.zeros(2), np.radians(REAL_LEVEL_JOINTS_DEG))
    if status != "ok":
        raise ValueError(f"실측 배치의 IK 실패 ({status})")
    mounts = {}
    for arm, side, angles in zip(ARMS, ("l", "r"), joints, strict=True):
        grip = home.site(f"grip_{side}")
        hand = _pose(grip.xpos, grip.xmat)
        mounts[arm] = hand @ np.linalg.inv(ik.forward_kinematics(angles))
    return mounts


class RealArmMirror(_Mirror):
    """실물에서 잰 관절각·판 기울기·공 위치를 그대로 그린다.

    판의 높이와 위치는 재지 않으므로 두 손의 가운데로 정한다. 기울기는 관절이 아니라 IMU 값을
    받으므로, 판이 손에서 밀리면 화면에서도 손과 어긋난다.
    그리퍼 모델이 실물 TCP보다 13 mm 짧아 손끝이 손잡이보다 조금 위에 그려진다.
    """

    # 실물 배치는 팔꿈치가 높다
    view_height_m = 0.15
    view_distance_m = 1.7

    def __init__(self, maze: Maze) -> None:
        self._mounts = real_mounts(maze)
        super().__init__(build_mirror_model(maze, self._mounts))
        self._ik = twintilt_core.IkController(twintilt_core.IkControllerConfig.real())
        grips = [self.model.site(f"grip_{side}").pos for side in ("l", "r")]
        self._grip_center = np.mean(grips, axis=0)  # 판 좌표

    def hand_positions(self, joints_rad: np.ndarray) -> np.ndarray:
        """(2,6) 관절각 → (2,3) 월드에서 본 두 손 위치 [m]."""
        return np.array(
            [
                (self._mounts[arm] @ self._ik.forward_kinematics(angles))[:3, 3]
                for arm, angles in zip(ARMS, joints_rad, strict=True)
            ]
        )

    def update(
        self,
        joints_rad: np.ndarray,
        tilt_rad: np.ndarray,
        ball_board_m: tuple[float, float, float],
    ) -> None:
        rotation = twintilt_core.board_rotation(tilt_rad)
        center = self.hand_positions(joints_rad).mean(axis=0)
        self._place(
            joints_rad, center - rotation @ self._grip_center, rotation, ball_board_m
        )
