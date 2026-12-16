"""PinholeBoardProjection(C++)을 MuJoCo 천장 카메라 영상으로 확인한다.

기운 판 위에 공을 놓고 top 카메라로 렌더링한 뒤, 영상에서 찾은 공 중심 픽셀을 판 좌표로 바꿔
시뮬레이션의 참값과 비교한다. 카메라 내부 파라미터와 판 자세는 MuJoCo 모델에서 직접 만든다
(실물에서는 RealSense SDK와 ArUco가 준다). 렌더링(OpenGL)이 안 되는 환경에서는 건너뛴다.
"""

from __future__ import annotations

import math
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import pytest
import twintilt_core as core

from twintilt.sim.maze_gen import curriculum_maze
from twintilt.sim.maze_model import (
    BALL_BODY,
    ball_pos_board_m,
    build_model,
)

CAMERA = "top"
WIDTH, HEIGHT = 640, 480
# MuJoCo 카메라(x 오른쪽, y 위, -z 앞) → OpenCV 카메라(x 오른쪽, y 아래, z 앞)
MJ_TO_CV = np.diag([1.0, -1.0, -1.0])
TILT_RAD = math.radians(12.0)


def intrinsics(model: mujoco.MjModel) -> core.CameraIntrinsics:
    """MuJoCo 카메라의 세로 화각에서 핀홀 내부 파라미터 (왜곡 없음, 정사각 픽셀)."""
    fovy = math.radians(model.cam(CAMERA).fovy[0])
    k = core.CameraIntrinsics()
    k.fx = k.fy = (HEIGHT / 2) / math.tan(fovy / 2)
    k.cx, k.cy = (WIDTH - 1) / 2, (HEIGHT - 1) / 2  # 픽셀 원점은 왼쪽 위 픽셀의 중심
    return k


def board_pose(data: mujoco.MjData) -> core.BoardPose:
    """판(board_origin site) → OpenCV 카메라 변환. 실물에서는 ArUco 자세 추정이 이 값을 준다."""
    cam = data.cam(CAMERA)
    world_to_cv = MJ_TO_CV @ cam.xmat.reshape(3, 3).T
    site = data.site("board_origin")
    pose = core.BoardPose()
    pose.rotation = world_to_cv @ site.xmat.reshape(3, 3)
    pose.translation_m = world_to_cv @ (site.xpos - cam.xpos)
    return pose


def place(model, data, pitch: float, roll: float, xy: tuple[float, float]) -> None:
    """판을 (pitch, roll)로 기울이고 공을 판 좌표 xy에 바닥에 닿게 놓는다 (시뮬레이션은 진행하지 않음)."""
    mujoco.mj_resetData(model, data)
    data.qpos[model.joint("gimbal_pitch").qposadr[0]] = pitch
    data.qpos[model.joint("gimbal_roll").qposadr[0]] = roll
    mujoco.mj_forward(model, data)
    site = data.site("board_origin")
    radius = model.geom(BALL_BODY).size[0]
    center = site.xpos + site.xmat.reshape(3, 3) @ np.array([xy[0], xy[1], radius])
    qadr = model.joint("ball_free").qposadr[0]
    data.qpos[qadr : qadr + 3] = center
    data.qpos[qadr + 3 : qadr + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(model, data)


def ball_centroid_px(image: np.ndarray) -> np.ndarray:
    """주황 공 픽셀의 무게중심 (x, y) [px]."""
    rgb = image.astype(float)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mask = (r > 60) & (g < 0.8 * r) & (b < 0.5 * r)
    ys, xs = np.nonzero(mask)
    assert len(xs) > 500, "공이 영상에 보이지 않는다"
    return np.array([xs.mean(), ys.mean()])


@pytest.fixture(scope="module")
def scene():
    model = build_model(curriculum_maze(1))
    # 공과 색이 비슷한 손잡이(주황)와 원점 표시를 숨긴다
    for name in ("handle_l", "handle_r"):
        model.geom(name).rgba[3] = 0.0
    model.site("board_origin").rgba[3] = 0.0
    data = mujoco.MjData(model)
    try:
        renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
    except (
        mujoco.FatalError,
        RuntimeError,
        OSError,
        ImportError,
    ) as exc:  # GL을 쓸 수 없는 환경
        pytest.skip(f"MuJoCo 렌더링 불가: {exc}")
    yield model, data, renderer
    renderer.close()


CASES = [
    (0.0, 0.0, (0.0, 0.0)),
    (0.0, 0.0, (0.10, -0.08)),
    (TILT_RAD, 0.0, (0.11, 0.05)),
    (0.0, -TILT_RAD, (-0.09, 0.10)),
    (TILT_RAD, TILT_RAD, (-0.11, -0.10)),
    (-TILT_RAD, TILT_RAD, (0.08, 0.11)),
]


@pytest.mark.parametrize("pitch,roll,xy", CASES)
def test_rendered_ball_maps_to_true_board_position(scene, pitch, roll, xy):
    model, data, renderer = scene
    place(model, data, pitch, roll, xy)
    truth = np.array(ball_pos_board_m(data)[:2])
    np.testing.assert_allclose(truth, xy, atol=1e-9)

    renderer.update_scene(data, camera=CAMERA)
    centroid = ball_centroid_px(renderer.render())

    projection = core.PinholeBoardProjection(
        intrinsics(model), plane_height_m=model.geom(BALL_BODY).size[0]
    )
    assert projection.set_pose(board_pose(data))

    board = projection.pixel_to_board(centroid)
    assert board is not None
    # 영상 공 중심(무게중심)과 참값 차이: 픽셀 양자화·원근 편향 포함 1 mm 이내
    assert np.linalg.norm(board - truth) < 0.001

    pixel = projection.board_to_pixel(truth)
    assert pixel is not None
    assert np.linalg.norm(pixel - centroid) < 1.0


def test_floor_plane_would_be_off_on_tilted_board(scene):
    """바닥 평면 기준으로 바꾸면 기운 판 가장자리에서 수 mm 어긋난다 (공 중심 평면을 쓰는 이유)."""
    model, data, renderer = scene
    place(model, data, TILT_RAD, 0.0, (0.11, 0.0))
    truth = np.array(ball_pos_board_m(data)[:2])
    renderer.update_scene(data, camera=CAMERA)
    centroid = ball_centroid_px(renderer.render())

    floor = core.PinholeBoardProjection(intrinsics(model), plane_height_m=0.0)
    assert floor.set_pose(board_pose(data))
    assert np.linalg.norm(floor.pixel_to_board(centroid) - truth) > 0.003


def test_binding_without_pose_returns_none():
    k = core.CameraIntrinsics()
    k.fx = k.fy = 600.0
    projection = core.PinholeBoardProjection(k, 0.02)
    assert not projection.has_pose
    assert projection.pixel_to_board([320.0, 240.0]) is None
    assert projection.board_to_pixel([0.0, 0.0]) is None
    bad = core.BoardPose()
    bad.rotation = np.eye(3) * 2.0
    assert not projection.set_pose(bad)


def test_binding_rejects_bad_intrinsics():
    with pytest.raises(ValueError):
        core.PinholeBoardProjection(core.CameraIntrinsics(), 0.02)  # fx = 0
