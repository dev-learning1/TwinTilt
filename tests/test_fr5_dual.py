"""FR5 두 팔 모델 (assets/mjcf/fr5_dual.xml)."""

from __future__ import annotations

import itertools

import mujoco
import numpy as np
import pytest

from twintilt.sim.fr5_model import ARMS, build_dual_model
from twintilt.sim.maze_model import REPO_ROOT, load_maze

HANDLE_Z_M = 0.005


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return build_dual_model(load_maze(REPO_ROOT / "configs" / "mazes" / "real.yaml"))


def _home(model: mujoco.MjModel) -> mujoco.MjData:
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    return data


def _solve_ik(model, data, arm, target_pos, target_mat) -> np.ndarray:
    """arm의 grasp site를 목표 자세로 옮기는 관절각 (시험용 수치 IK)."""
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
    assert np.linalg.norm(err) < 1e-4, f"{arm} IK 실패"
    low, high = model.jnt_range[joints].T
    q = data.qpos[qadr].copy()
    assert np.all(q > low) and np.all(q < high), f"{arm} 관절 한계: {np.degrees(q)}"
    return q


def _tilted_targets(model, data, pitch, roll):
    """판을 중심 기준으로 (pitch, roll) 기울였을 때 두 손의 목표 자세."""
    quat_p, quat_r, quat = np.zeros(4), np.zeros(4), np.zeros(4)
    mujoco.mju_axisAngle2Quat(quat_p, np.array([0.0, 1.0, 0.0]), pitch)
    mujoco.mju_axisAngle2Quat(quat_r, np.array([-1.0, 0.0, 0.0]), roll)
    mujoco.mju_mulQuat(quat, quat_p, quat_r)
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, quat)
    rot = rot.reshape(3, 3)
    board = data.body("board")
    home_rot = board.xmat.reshape(3, 3)
    targets = {}
    for arm, side in zip(ARMS, ("l", "r"), strict=True):
        grip = data.site(f"grip_{side}")
        offset = home_rot.T @ (grip.xpos - board.xpos)
        mat = rot @ home_rot.T @ grip.xmat.reshape(3, 3)
        targets[arm] = (board.xpos + rot @ offset, mat)
    return targets


def test_home_grips_handles(model):
    data = _home(model)
    for arm, side in zip(ARMS, ("l", "r"), strict=True):
        grasp = data.site(f"{arm}_grasp")
        grip = data.site(f"grip_{side}")
        assert np.linalg.norm(grasp.xpos - grip.xpos) < 1e-4
        np.testing.assert_allclose(grasp.xmat, grip.xmat, atol=1e-3)
        assert abs(grip.xpos[2] - data.body("board").xpos[2] - HANDLE_Z_M) < 1e-6
    assert data.ncon == 0, "시작 자세에서 겹치는 형상이 있다"


def test_home_holds_board_level(model):
    data = _home(model)
    start = data.body("board").xpos.copy()
    for _ in range(1500):  # 3초
        mujoco.mj_step(model, data)
    board = data.body("board")
    up = board.xmat.reshape(3, 3)[:, 2]
    assert np.degrees(np.arccos(up[2])) < 0.1
    assert np.linalg.norm(board.xpos - start) < 0.002


@pytest.mark.parametrize(
    "pitch_deg,roll_deg", list(itertools.product((-15, 0, 15), repeat=2))
)
def test_arms_reach_tilt_limits(model, pitch_deg, roll_deg):
    home = _home(model)
    pitch, roll = np.radians(pitch_deg), np.radians(roll_deg)
    targets = _tilted_targets(model, home, pitch, roll)

    data = _home(model)
    goal = {a: _solve_ik(model, data, a, *targets[a]) for a in ARMS}

    # 구동기 목표를 2초에 걸쳐 옮기고 1초 기다린다
    data = _home(model)
    start = data.ctrl.copy()
    end = start.copy()
    for arm in ARMS:
        for i, q in enumerate(goal[arm], start=1):
            end[model.actuator(f"{arm}_a{i}").id] = q
    for step in range(1500):
        data.ctrl[:] = start + (end - start) * min(step / 1000, 1.0)
        mujoco.mj_step(model, data)

    up = data.body("board").xmat.reshape(3, 3)[:, 2]
    want = [np.cos(roll) * np.sin(pitch), np.sin(roll), np.cos(roll) * np.cos(pitch)]
    assert np.degrees(np.arccos(np.clip(up @ want, -1, 1))) < 0.3
    assert data.ncon == 0
