"""미로 yaml을 읽어 미로판 MuJoCo 모델을 조립한다.

- 미로 데이터 형식: docs/obs_spec.md 2절
- 기본 모델(판 바닥, 손잡이, 가상 짐벌 관절, 공): assets/mjcf/maze_board.xml
- 외벽과 내부 벽은 yaml 값으로 body "board"에 붙인다. 판 크기와 벽 높이·두께를 yaml 한 곳에서만 관리하기 위해서다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
BOARD_XML = REPO_ROOT / "assets" / "mjcf" / "maze_board.xml"

BOARD_BODY = "board"
BALL_BODY = "ball"
WALL_CLASS = "maze_wall"  # 내부 벽
OUTER_WALL_CLASS = "maze_outer_wall"  # 외벽 (반발만 내부 벽과 다르다)


@dataclass(frozen=True)
class Maze:
    """미로 한 개. 좌표는 판 좌표계 [m]."""

    name: str
    board_size_m: tuple[float, float]  # 판 안쪽 [X, Y]
    outer_wall_height_m: float
    inner_wall_height_m: float
    wall_thickness_m: float
    ball_radius_m: float
    ball_mass_kg: float
    start_m: tuple[float, float]
    exit_m: tuple[float, float]
    exit_radius_m: float
    walls_m: list[tuple[float, float, float, float]] = field(default_factory=list)

    def inner_wall_length_m(self) -> float:
        """내부 벽 길이 합계 [m]."""
        return sum(math.hypot(x2 - x1, y2 - y1) for x1, y1, x2, y2 in self.walls_m)

    def outer_walls_m(self) -> list[tuple[float, float, float, float]]:
        """외벽 4면의 중심선. 벽 안쪽 면이 판 안쪽 경계(±board_size/2)에 오도록 둔다."""
        cx = self.board_size_m[0] / 2 + self.wall_thickness_m / 2
        cy = self.board_size_m[1] / 2 + self.wall_thickness_m / 2
        return [
            (-cx, -cy, cx, -cy),
            (cx, -cy, cx, cy),
            (cx, cy, -cx, cy),
            (-cx, cy, -cx, -cy),
        ]


def load_maze(path: str | Path) -> Maze:
    """미로 yaml을 읽고 값이 판 안에 있는지 검사한다."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    maze = Maze(
        name=str(raw["name"]),
        board_size_m=_xy(raw["board_size_m"], "board_size_m"),
        outer_wall_height_m=float(raw["outer_wall_height_m"]),
        inner_wall_height_m=float(raw["inner_wall_height_m"]),
        wall_thickness_m=float(raw["wall_thickness_m"]),
        ball_radius_m=float(raw["ball_radius_m"]),
        ball_mass_kg=float(raw["ball_mass_kg"]),
        start_m=_xy(raw["start_m"], "start_m"),
        exit_m=_xy(raw["exit_m"], "exit_m"),
        exit_radius_m=float(raw["exit_radius_m"]),
        walls_m=[_segment(w) for w in raw.get("walls_m") or []],
    )

    if min(maze.board_size_m) <= 0:
        raise ValueError(f"판 크기가 0 이하: {maze.board_size_m}")
    hx, hy = maze.board_size_m[0] / 2, maze.board_size_m[1] / 2
    for label, (x, y) in (("start_m", maze.start_m), ("exit_m", maze.exit_m)):
        if abs(x) > hx or abs(y) > hy:
            raise ValueError(f"{label}가 판 밖에 있다: {(x, y)}")
    for w in maze.walls_m:
        if any(abs(v) > hx + 1e-9 for v in w[0::2]) or any(
            abs(v) > hy + 1e-9 for v in w[1::2]
        ):
            raise ValueError(f"벽이 판 밖에 있다: {w}")
        if math.hypot(w[2] - w[0], w[3] - w[1]) <= 0:
            raise ValueError(f"길이가 0인 벽: {w}")
    return maze


def build_spec(maze: Maze, xml_path: str | Path = BOARD_XML) -> mujoco.MjSpec:
    """기본 모델에 벽·출구 표시를 붙이고 공을 출발점에 둔 MjSpec을 만든다."""
    spec = mujoco.MjSpec.from_file(str(xml_path))
    board = spec.body(BOARD_BODY)
    wall_default = spec.find_default(WALL_CLASS)
    outer_wall_default = spec.find_default(OUTER_WALL_CLASS)

    for i, seg in enumerate(maze.outer_walls_m()):
        _add_wall(
            board,
            outer_wall_default,
            f"outer_{i}",
            seg,
            maze.wall_thickness_m,
            maze.outer_wall_height_m,
        )
    for i, seg in enumerate(maze.walls_m):
        _add_wall(
            board,
            wall_default,
            f"wall_{i}",
            seg,
            maze.wall_thickness_m,
            maze.inner_wall_height_m,
        )

    # 출구 위치 표시 (충돌 없음). 성공 판정은 거리로 한다 (obs_spec 6절)
    board.add_geom(
        name="exit_marker",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[maze.exit_radius_m, 0.0005, 0],
        pos=[maze.exit_m[0], maze.exit_m[1], 0.0005],
        rgba=[0.1, 0.1, 0.1, 1],
        contype=0,
        conaffinity=0,
    )

    # 바닥은 외벽 바깥까지 덮고, 손잡이는 왼쪽·오른쪽 외벽 바깥에 붙인다 (판 크기를 yaml 한 곳에서 관리)
    outer_x = maze.board_size_m[0] / 2 + maze.wall_thickness_m
    outer_y = maze.board_size_m[1] / 2 + maze.wall_thickness_m
    floor = spec.geom("board_floor")
    floor.size = [outer_x, outer_y, floor.size[2]]
    for name, sign in (("handle_l", -1), ("handle_r", 1)):
        handle = spec.geom(name)
        handle.pos = [sign * (outer_x + handle.size[0]), handle.pos[1], handle.pos[2]]

    ball_geom = spec.geom(BALL_BODY)
    ball_geom.size = [maze.ball_radius_m, 0, 0]
    ball_geom.mass = maze.ball_mass_kg
    return spec


def build_model(maze: Maze, xml_path: str | Path = BOARD_XML) -> mujoco.MjModel:
    """미로를 붙인 MjModel을 만든다. 공의 초기 위치는 reset_ball()로 정한다."""
    return build_spec(maze, xml_path).compile()


def reset_ball(
    model: mujoco.MjModel, data: mujoco.MjData, xy_m: tuple[float, float]
) -> None:
    """판을 수평으로 두고, 공을 판 좌표계 xy_m 위(바닥에 닿게)에 정지 상태로 놓는다."""
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    origin = data.site("board_origin").xpos
    radius = model.geom(BALL_BODY).size[0]
    qadr = model.joint("ball_free").qposadr[0]
    data.qpos[qadr : qadr + 3] = [
        origin[0] + xy_m[0],
        origin[1] + xy_m[1],
        origin[2] + radius,
    ]
    data.qpos[qadr + 3 : qadr + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(model, data)


def ball_pos_board_m(data: mujoco.MjData) -> tuple[float, float, float]:
    """공 중심의 판 좌표계 위치 [m]."""
    site = data.site("board_origin")
    rel = data.body(BALL_BODY).xpos - site.xpos
    local = site.xmat.reshape(3, 3).T @ rel
    return float(local[0]), float(local[1]), float(local[2])


def _add_wall(body, default, name, seg, thickness_m, height_m) -> None:
    x1, y1, x2, y2 = seg
    length = math.hypot(x2 - x1, y2 - y1)
    angle = math.atan2(y2 - y1, x2 - x1)
    body.add_geom(
        default,
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        # 끝을 두께의 절반만큼 늘려, 직각으로 만나는 벽 사이에 틈이 생기지 않게 한다
        size=[length / 2 + thickness_m / 2, thickness_m / 2, height_m / 2],
        pos=[(x1 + x2) / 2, (y1 + y2) / 2, height_m / 2],
        quat=[math.cos(angle / 2), 0, 0, math.sin(angle / 2)],
    )


def _xy(v, label) -> tuple[float, float]:
    if len(v) != 2:
        raise ValueError(f"{label}는 [x, y] 형식이어야 한다: {v}")
    return float(v[0]), float(v[1])


def _segment(v) -> tuple[float, float, float, float]:
    if len(v) != 4:
        raise ValueError(f"벽은 [x1, y1, x2, y2] 형식이어야 한다: {v}")
    return float(v[0]), float(v[1]), float(v[2]), float(v[3])
