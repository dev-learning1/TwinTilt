"""Maze로 C++ 거리맵(twintilt_core.DistanceMap)을 만든다.

거리 계산은 core/src/sim/distance_map.cpp 한 곳에서만 한다 (CONVENTIONS.md 9.3절).
C++에는 YAML 라이브러리가 없으므로 여기서는 읽은 미로 값을 넘기기만 한다.
"""

from __future__ import annotations

import twintilt_core

from twintilt.sim.maze_model import Maze


def make_distance_map(
    maze: Maze, config: twintilt_core.DistanceMapConfig | None = None
) -> twintilt_core.DistanceMap:
    """미로의 거리맵을 만든다. 표를 한 번 계산하므로 미로마다 한 번 만들어 재사용한다.

    Args:
        maze: load_maze 또는 미로 생성기가 만든 미로. 좌표는 판 좌표계 [m].
        config: 거리맵 설정. None이면 C++ 기본값(격자 0.5 mm, 앞보기 50 mm, 출구 30 mm).
    """
    geometry = twintilt_core.MazeGeometry()
    geometry.board_size_m = maze.board_size_m
    geometry.walls_m = list(maze.walls_m)
    geometry.exit_m = maze.exit_m
    geometry.wall_thickness_m = maze.wall_thickness_m
    geometry.ball_radius_m = maze.ball_radius_m
    if config is None:
        config = twintilt_core.DistanceMapConfig()
    return twintilt_core.DistanceMap(geometry, config)
