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


MAZE_NAMES = ["curriculum_1_empty", "curriculum_2_l", "real"]


@pytest.fixture(scope="module", params=MAZE_NAMES)
def named_map(request):
    maze = load_maze(MAZE_DIR / f"{request.param}.yaml")
    return maze, make_distance_map(maze)


def test_connected_and_close_to_python_from_start(named_map):
    """커리큘럼 1·2단계와 실제 미로 모두 출발점에서 출구까지 이어진다."""
    maze, distance_map = named_map
    field = _PathField(maze)
    path = distance_map.query(maze.start_m).path_dist_m
    assert path == pytest.approx(field.dist[field.cell(maze.start_m)], abs=0.005)


def test_empty_maze_direction_matches_straight_query():
    """벽이 없으면 방향이 EmptyBoardPathQuery(출구 직선)와 1.5° 안에서 같다."""
    maze = load_maze(MAZE_DIR / "curriculum_1_empty.yaml")
    distance_map = make_distance_map(maze)
    straight = twintilt_core.testing.EmptyBoardPathQuery(maze.exit_m, 1.0)
    rng = np.random.default_rng(1)
    for pos in rng.uniform([-0.128, -0.125], [0.128, 0.125], (500, 2)):
        cos = distance_map.query(pos).waypoint_dir @ straight.query(pos).waypoint_dir
        assert cos > math.cos(math.radians(1.5)), pos


def test_path_dist_observation_stays_in_unit_range(named_map):
    maze, distance_map = named_map
    env_config = load_env_config(REPO_ROOT / "configs" / "env.yaml")
    builder = twintilt_core.ObsBuilder(
        make_obs_config(env_config, maze.board_size_m), distance_map
    )
    rng = np.random.default_rng(2)
    for pos in rng.uniform([-0.150, -0.1465], [0.150, 0.1465], (500, 2)):
        obs = builder.build(pos, [0.0, 0.0])
        assert np.isfinite(obs).all()
        assert 0.0 <= obs[10] <= 1.0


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
