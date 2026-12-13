"""FR5 두 팔의 수치 IK (감쇠 최소제곱). 시뮬레이션 확인·화면 표시용이며 실물 제어에는 쓰지 않는다."""

from __future__ import annotations

import mujoco
import numpy as np

from twintilt.sim.fr5_model import ARMS


def tilt_rotation(pitch_rad: float, roll_rad: float) -> np.ndarray:
    """판 회전 행렬. 부호는 docs/obs_spec.md 1절 (pitch: +Y축, roll: -X축)."""
    quat_p, quat_r, quat, mat = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(9)
    mujoco.mju_axisAngle2Quat(quat_p, np.array([0.0, 1.0, 0.0]), pitch_rad)
    mujoco.mju_axisAngle2Quat(quat_r, np.array([-1.0, 0.0, 0.0]), roll_rad)
    mujoco.mju_mulQuat(quat, quat_p, quat_r)
    mujoco.mju_quat2Mat(mat, quat)
    return mat.reshape(3, 3)


def tilted_targets(
    model: mujoco.MjModel, home: mujoco.MjData, rot: np.ndarray
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """판을 중심 기준으로 rot만큼 돌렸을 때 두 손의 목표 (위치, 회전 행렬).

    home은 판이 수평인 자세에서 mj_forward한 상태다.
    """
    board = home.body("board")
    home_rot = board.xmat.reshape(3, 3)
    targets = {}
    for arm, side in zip(ARMS, ("l", "r"), strict=True):
        grip = home.site(f"grip_{side}")
        offset = home_rot.T @ (grip.xpos - board.xpos)
        mat = rot @ home_rot.T @ grip.xmat.reshape(3, 3)
        targets[arm] = (board.xpos + rot @ offset, mat)
    return targets


def solve_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    arm: str,
    target_pos: np.ndarray,
    target_mat: np.ndarray,
) -> np.ndarray:
    """arm의 grasp site를 목표 자세로 옮기는 관절각 [rad]. data의 지금 자세에서 시작한다.

    data.qpos의 그 팔 관절도 바뀐다.

    Raises:
        ValueError: 목표에 닿지 못하거나 관절 한계를 넘을 때.
    """
    joints = [model.joint(f"{arm}_j{i}").id for i in range(1, 7)]
    qadr, vadr = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    site = model.site(f"{arm}_grasp").id
    jac = np.zeros((6, model.nv))
    for _ in range(100):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mat = data.site_xmat[site].reshape(3, 3)
        err_rot = 0.5 * sum(np.cross(mat[:, i], target_mat[:, i]) for i in range(3))
        err = np.r_[target_pos - data.site_xpos[site], err_rot]
        if np.linalg.norm(err) < 1e-6:
            break
        mujoco.mj_jacSite(model, data, jac[:3], jac[3:], site)
        j = jac[:, vadr]
        data.qpos[qadr] += j.T @ np.linalg.solve(j @ j.T + 1e-8 * np.eye(6), err)
    if np.linalg.norm(err) >= 1e-4:
        raise ValueError(f"{arm} IK 실패")
    low, high = model.jnt_range[joints].T
    q = data.qpos[qadr].copy()
    if not (np.all(q > low) and np.all(q < high)):
        raise ValueError(f"{arm} 관절 한계: {np.degrees(q)}")
    return q
