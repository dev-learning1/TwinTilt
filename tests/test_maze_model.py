"""미로판 모델 시험: 부호 규칙(obs_spec 1절), 판·손잡이 크기, 공 규격, 벽 충돌, 판 이탈 여부."""

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from twintilt.sim.maze_model import (
    Maze,
    ball_pos_board_m,
    build_model,
    load_maze,
    reset_ball,
)

REAL_MAZE = Path(__file__).resolve().parents[1] / "configs" / "mazes" / "real.yaml"
DEG = math.pi / 180


def _empty_maze() -> Maze:
    return Maze(
        name="empty",
        board_size_m=(0.300, 0.293),
        outer_wall_height_m=0.050,
        inner_wall_height_m=0.035,
        wall_thickness_m=0.003,
        ball_radius_m=0.020,
        ball_mass_kg=0.0027,
        start_m=(0.0, 0.0),
        exit_m=(-0.124, -0.1125),
        exit_radius_m=0.021,
    )


def _run(model, data, ctrl, seconds):
    data.ctrl[:] = ctrl
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)


def test_real_maze_matches_photo():
    maze = load_maze(REAL_MAZE)
    assert len(maze.walls_m) == 16
    # 벽 중심선 길이 합계. 좌표 오타를 잡기 위한 값으로, 실측 좌표(12.10)로 계산한 1.143 m다.
    # docs/maze_board.jpg 라벨 합계 116.3 cm와는 2.0 cm 다르다 (세로 벽 몇 개가 라벨보다 짧게 쟀다)
    assert maze.inner_wall_length_m() == pytest.approx(1.143, abs=0.001)
    # 판 안쪽 30.0 × 29.3 cm (docs/maze_board_coords.png 실측), 벽 두께 3 mm
    assert maze.board_size_m == pytest.approx((0.300, 0.293))
    assert maze.wall_thickness_m == pytest.approx(0.003)


def test_board_floor_and_handles_follow_board_size():
    maze = load_maze(REAL_MAZE)
    model = build_model(maze)
    assert model.geom("board_floor").size[:2] == pytest.approx(
        [0.153, 0.1495]
    )  # 외벽 바깥 306 × 299 mm
    for name, sign in (("handle_l", -1), ("handle_r", 1)):
        handle = model.geom(name)
        assert handle.size == pytest.approx(
            [0.0185, 0.0185, 0.005]
        )  # 37 × 37 mm, 높이 10 mm
        assert handle.pos[0] == pytest.approx(
            sign * (0.153 + 0.0185)
        )  # 외벽 바깥 면에 붙음
        assert handle.pos[1] == pytest.approx(0.0)


def test_wall_heights():
    model = build_model(load_maze(REAL_MAZE))
    assert model.geom("outer_0").size[2] * 2 == pytest.approx(0.050)
    assert model.geom("wall_0").size[2] * 2 == pytest.approx(0.035)


def test_wall_and_friction_values_from_real_measurement():
    """내부 벽·외벽의 반발과 바닥·공 마찰이 12.22 실측에 맞춘 값이다 (ENV_VERSION 3)."""
    model = build_model(load_maze(REAL_MAZE))
    names = [model.geom(i).name for i in range(model.ngeom)]
    outer = [n for n in names if n.startswith("outer_")]
    inner = [n for n in names if n.startswith("wall_")]
    assert len(outer) == 4 and len(inner) == 16
    for group, solref in ((outer, (-3e5, -500)), (inner, (-3e5, -50))):
        for name in group:
            geom = model.geom(name)
            assert tuple(geom.solref) == solref
            assert geom.priority[0] == 1
            assert geom.friction[0] == pytest.approx(0.4)
    # 바닥과 공 중 큰 값이 쓰이므로 둘 다 낮아야 한다
    assert model.geom("board_floor").friction[0] == pytest.approx(0.2)
    assert model.geom("ball").friction[0] == pytest.approx(0.2)


def test_ball_is_hollow_ping_pong_ball():
    model = build_model(load_maze(REAL_MAZE))
    ball = model.body("ball")
    assert ball.mass[0] == pytest.approx(0.0027)
    # 얇은 껍질 구: I = 2/3 m r^2
    assert ball.inertia == pytest.approx([2 / 3 * 0.0027 * 0.02**2] * 3, rel=1e-6)


def test_tilt_limits_are_15_deg():
    model = build_model(_empty_maze())
    for name in ("gimbal_pitch", "gimbal_roll"):
        assert model.joint(name).range == pytest.approx([-15 * DEG, 15 * DEG], rel=1e-5)
    for name in ("pitch", "roll"):
        assert model.actuator(name).ctrlrange == pytest.approx(
            [-15 * DEG, 15 * DEG], rel=1e-5
        )


@pytest.mark.parametrize(
    ("ctrl", "axis"),
    [
        ((5 * DEG, 0.0), 0),
        ((-5 * DEG, 0.0), 0),
        ((0.0, 5 * DEG), 1),
        ((0.0, -5 * DEG), 1),
    ],
)
def test_positive_tilt_rolls_ball_in_positive_direction(ctrl, axis):
    """obs_spec 1절: pitch > 0 이면 공이 +X로, roll > 0 이면 +Y로 구른다."""
    model = build_model(_empty_maze())
    data = mujoco.MjData(model)
    reset_ball(model, data, (0.0, 0.0))
    _run(model, data, ctrl, 0.5)

    pos = ball_pos_board_m(data)
    sign = np.sign(ctrl[axis])
    assert sign * pos[axis] > 0.02  # 0.5초에 2 cm 이상 이동
    assert abs(pos[1 - axis]) < 0.002  # 다른 축으로는 거의 움직이지 않음


def test_flat_board_holds_ball_still():
    model = build_model(load_maze(REAL_MAZE))
    data = mujoco.MjData(model)
    maze = load_maze(REAL_MAZE)
    reset_ball(model, data, maze.start_m)
    _run(model, data, (0.0, 0.0), 1.0)
    x, y, _ = ball_pos_board_m(data)
    assert math.hypot(x - maze.start_m[0], y - maze.start_m[1]) < 0.001


def test_wall_blocks_ball():
    """입구 통로 왼쪽 벽("10 세로 오른쪽", x = 0.0892~0.0919로 조금 기울어 있음)이 -X로 구르는 공을 막는다.

    기울기는 정책과 같이 한 스텝(0.05 s)에 1°씩 올린다 (obs_spec 4절).
    한 번에 15°로 올리면 판이 공을 튕겨 올려 벽을 넘긴다. 실제 제어에서는 생기지 않는 입력이다.
    """
    maze = load_maze(REAL_MAZE)
    model = build_model(maze)
    data = mujoco.MjData(model)
    reset_ball(model, data, maze.start_m)
    for step in range(1, 16):
        _run(model, data, (-step * DEG, 0.0), 0.05)
    _run(model, data, (-15 * DEG, 0.0), 1.0)

    x, y, _ = ball_pos_board_m(data)
    assert y > 0.044 + maze.ball_radius_m  # 벽 아래 끝(y = 0.044)을 돌아 나가지 않음
    wall_face = 0.0892 + maze.wall_thickness_m / 2  # 벽에서 가장 왼쪽(위 끝)
    assert x >= wall_face + maze.ball_radius_m - 0.001


def test_ball_stays_on_board_under_random_tilts():
    maze = load_maze(REAL_MAZE)
    model = build_model(maze)
    data = mujoco.MjData(model)
    reset_ball(model, data, maze.start_m)
    rng = np.random.default_rng(0)
    target = np.zeros(2)
    hx, hy = maze.board_size_m[0] / 2, maze.board_size_m[1] / 2

    for _ in range(200):  # 20Hz × 10초
        target = np.clip(target + rng.uniform(-1, 1, 2) * DEG, -15 * DEG, 15 * DEG)
        _run(model, data, target, 0.05)
        x, y, z = ball_pos_board_m(data)
        assert abs(x) <= hx - maze.ball_radius_m + 0.001
        assert abs(y) <= hy - maze.ball_radius_m + 0.001
        assert z == pytest.approx(
            maze.ball_radius_m, abs=0.003
        )  # 바닥 위에 있음 (벽을 넘지 않음)
