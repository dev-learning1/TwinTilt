"""C++ 거리맵(twintilt_core.DistanceMap)을 실제·커리큘럼 미로에서 확인한다 (docs/obs_spec.md 3.2절)."""

import math

import numpy as np
import pytest
import twintilt_core

from twintilt.envs.obs import load_env_config, make_obs_config
from twintilt.sim.distance_map import make_distance_map
from twintilt.sim.maze_gen import MAZE_DIR, REAL_MAZE, _PathField
from twintilt.sim.maze_model import REPO_ROOT, load_maze


@pytest.fixture(scope="module")
def real_maze():
    return load_maze(REAL_MAZE)


@pytest.fixture(scope="module")
def real_map(real_maze):
    return make_distance_map(real_maze)


def test_real_start_is_connected(real_maze, real_map):
    """가장 좁은 40.5 mm 통로가 막히지 않아 출발점에서 출구까지 이어진다."""
    d_max = real_map.max_path_dist_m()
    info = real_map.query(real_maze.start_m)
    straight = math.dist(real_maze.start_m, real_maze.exit_m)
    assert d_max > 0
    assert math.isfinite(info.path_dist_m)
    # 막혀 있으면 가까운 다른 칸 값이 나오므로, 벽을 돌아가는 길이인지도 본다
    assert straight < info.path_dist_m <= d_max
    assert np.linalg.norm(info.waypoint_dir) == pytest.approx(1.0)


def test_empty_maze_matches_straight_distance():
    """벽이 없으면 직선 거리와 같다. 8방향 격자라 최대 8.24 %(22.5° 방향) 길어진다."""
    maze = load_maze(MAZE_DIR / "curriculum_1_empty.yaml")
    distance_map = make_distance_map(maze)
    rng = np.random.default_rng(0)
    for pos in rng.uniform([-0.128, -0.125], [0.128, 0.125], (500, 2)):
        straight = math.dist(pos, maze.exit_m)
        path = distance_map.query(pos).path_dist_m
        assert straight - 0.001 <= path <= straight * 1.0824 + 0.001, pos


def test_real_matches_python_path_field(real_maze, real_map):
    """maze_gen의 1 mm 격자 거리와 몇 mm 안에서 같다 (벽 여유·대각선 규칙이 조금 다르다)."""
    field = _PathField(real_maze)
    diffs = []
    for iy in range(0, len(field.ys), 4):
        for ix in range(0, len(field.xs), 4):
            # 벽에서 1 mm 이상 떨어진 칸만 비교한다
            if field.clearance[iy, ix] < 0.001 or not np.isfinite(field.dist[iy, ix]):
                continue
            pos = (field.xs[ix], field.ys[iy])
            diffs.append(real_map.query(pos).path_dist_m - field.dist[iy, ix])
    assert len(diffs) > 500
    assert np.max(np.abs(diffs)) < 0.005


def test_plugs_into_obs_builder(real_maze, real_map):
    env_config = load_env_config(REPO_ROOT / "configs" / "env.yaml")
    builder = twintilt_core.ObsBuilder(
        make_obs_config(env_config, real_maze.board_size_m), real_map
    )
    obs = builder.build(real_maze.start_m, [0.0, 0.0])
    assert obs.shape == (11,)
    assert np.isfinite(obs).all()
    assert 0.0 < obs[10] <= 1.0


def test_invalid_geometry_raises():
    with pytest.raises(ValueError):
        twintilt_core.DistanceMap(twintilt_core.MazeGeometry())
