"""FR5 두 팔 모델(assets/mjcf/fr5_dual.xml)에 미로 벽을 붙여 조립한다.

학습 환경은 maze_model.py(가상 짐벌)를 쓴다. 이 모델은 IK 제어기와 안전 기능을
시뮬레이션에서 확인하기 위한 것이다.
"""

from __future__ import annotations

from pathlib import Path

import mujoco

from twintilt.sim.maze_model import BOARD_BODY, REPO_ROOT, WALL_CLASS, Maze, _add_wall

DUAL_ARM_XML = REPO_ROOT / "assets" / "mjcf" / "fr5_dual.xml"
ARMS = ("arm_l", "arm_r")


def build_dual_spec(maze: Maze, xml_path: str | Path = DUAL_ARM_XML) -> mujoco.MjSpec:
    """두 팔이 벽까지 붙은 미로판을 들고 있는 MjSpec을 만든다.

    손잡이와 잡는 점의 위치는 yaml의 판 크기에 맞춰 옮긴다. keyframe "home"은
    real.yaml의 판 크기에 맞춘 값이라, 판 크기가 다르면 다시 계산해야 한다.
    """
    spec = mujoco.MjSpec.from_file(str(xml_path))
    board = spec.body(BOARD_BODY)
    wall_default = spec.find_default(WALL_CLASS)

    walls = [(s, maze.outer_wall_height_m) for s in maze.outer_walls_m()]
    walls += [(s, maze.inner_wall_height_m) for s in maze.walls_m]
    for i, (seg, height_m) in enumerate(walls):
        _add_wall(
            board, wall_default, f"wall_{i}", seg, maze.wall_thickness_m, height_m
        )

    outer_x = maze.board_size_m[0] / 2 + maze.wall_thickness_m
    outer_y = maze.board_size_m[1] / 2 + maze.wall_thickness_m
    floor = spec.geom("board_floor")
    floor.size = [outer_x, outer_y, floor.size[2]]
    for side, sign in (("l", -1), ("r", 1)):
        handle = spec.geom(f"handle_{side}")
        x = sign * (outer_x + handle.size[0])
        handle.pos = [x, handle.pos[1], handle.pos[2]]
        grip = spec.site(f"grip_{side}")
        grip.pos = [x, grip.pos[1], grip.pos[2]]
    return spec


def build_dual_model(maze: Maze, xml_path: str | Path = DUAL_ARM_XML) -> mujoco.MjModel:
    """미로를 붙인 두 팔 MjModel을 만든다."""
    return build_dual_spec(maze, xml_path).compile()
