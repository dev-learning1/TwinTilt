"""FR5 두 팔 모델 (assets/mjcf/fr5_dual.xml)."""

from __future__ import annotations

import itertools

import mujoco
import numpy as np
import pytest
import twintilt_core

from twintilt.sim.fr5_mirror import DualArmMirror, ik_config_from_model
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
    pitch, roll = np.radians(pitch_deg), np.radians(roll_deg)
    home = _home(model)
    seed = [[home.joint(f"{a}_j{i}").qpos[0] for i in range(1, 7)] for a in ARMS]
    ik = twintilt_core.IkController(ik_config_from_model(model))
    status, joints = ik.solve((pitch, roll), seed)
    assert status == "ok"
    goal = dict(zip(ARMS, joints, strict=True))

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


def test_mirror_follows_board_and_ball():
    mirror = DualArmMirror(load_maze(REPO_ROOT / "configs" / "mazes" / "real.yaml"))
    tilt = np.radians((10, -5))
    rot = twintilt_core.board_rotation(tilt)
    joints = mirror.update(tilt, (0.05, -0.03, 0.02))
    board = mirror.data.body("board")
    np.testing.assert_allclose(board.xmat.reshape(3, 3), rot, atol=1e-6)
    ball = rot.T @ (mirror.data.body("ball").xpos - board.xpos)
    np.testing.assert_allclose(ball, (0.05, -0.03, 0.02), atol=1e-6)
    for arm, side in zip(ARMS, ("l", "r"), strict=True):
        grasp = mirror.data.site(f"{arm}_grasp").xpos
        assert np.linalg.norm(grasp - mirror.data.site(f"grip_{side}").xpos) < 1e-4
        assert joints[arm].shape == (6,)
