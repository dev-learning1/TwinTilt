"""C++ IK 제어기의 상수가 MuJoCo 모델과 같은지 확인한다 (core/src/control/ik_controller.cpp)."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
import twintilt_core

from twintilt.sim.fr5_mirror import ik_config_from_model
from twintilt.sim.fr5_model import ARMS, build_dual_model
from twintilt.sim.maze_model import REPO_ROOT, load_maze

JOINTS = range(1, 7)


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return build_dual_model(load_maze(REPO_ROOT / "configs" / "mazes" / "real.yaml"))


def _random_joints(model: mujoco.MjModel, arm: str, rng) -> np.ndarray:
    low, high = np.array([model.joint(f"{arm}_j{i}").range for i in JOINTS]).T
    return rng.uniform(low, high)


@pytest.mark.parametrize("arm", ARMS)
def test_forward_kinematics_matches_mjcf(model, arm):
    ik = twintilt_core.IkController()
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    adr = [model.joint(f"{arm}_j{i}").qposadr[0] for i in JOINTS]
    for _ in range(50):
        q = _random_joints(model, arm, rng)
        data.qpos[adr] = q
        mujoco.mj_kinematics(model, data)
        base = data.body(f"{arm}_base_link")
        base_rot = base.xmat.reshape(3, 3)
        site = data.site(f"{arm}_grasp")
        pose = ik.forward_kinematics(q)
        np.testing.assert_allclose(
            pose[:3, 3], base_rot.T @ (site.xpos - base.xpos), atol=1e-6
        )
        np.testing.assert_allclose(
            pose[:3, :3], base_rot.T @ site.xmat.reshape(3, 3), atol=1e-5
        )


def test_default_layout_matches_mjcf(model):
    """기본 설정의 베이스·손잡이 배치가 fr5_dual.xml에서 읽은 것과 같다."""
    from_model = twintilt_core.IkController(ik_config_from_model(model))
    default = twintilt_core.IkController()
    seed = model.key("home").qpos[
        [[model.joint(f"{a}_j{i}").qposadr[0] for i in JOINTS] for a in ARMS]
    ]
    tilt = np.radians((12, -9))
    status_a, joints_a = from_model.solve(tilt, seed)
    status_b, joints_b = default.solve(tilt, seed)
    assert status_a == status_b == "ok"
    np.testing.assert_allclose(joints_a, joints_b, atol=1e-4)


def test_failure_returns_seed():
    ik = twintilt_core.IkController()
    seed = np.zeros((2, 6))
    status, joints = ik.solve((np.nan, 0.0), seed)
    assert status == "invalid_input"
    np.testing.assert_array_equal(joints, seed)


def test_real_config_solves_from_start_pose():
    """실제 배치: 12.17 시작 자세(arm_l=.3, arm_r=.2)에서 판 수평·기울임 모두 풀린다."""
    config = twintilt_core.IkControllerConfig.real()
    ik = twintilt_core.IkController(config)
    start = np.radians(
        [
            [16.77, -109.42, -129.23, -29.54, 91.03, 17.30],
            [-10.06, -68.15, 123.28, -146.23, -89.01, -12.24],
        ]
    )
    for tilt in ([0.0, 0.0], [0.1, -0.1], [-0.2, 0.2]):
        status, _ = ik.solve(np.array(tilt), start)
        assert status == "ok"
