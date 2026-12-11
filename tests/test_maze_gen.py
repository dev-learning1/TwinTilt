"""미로 생성기 시험: 커리큘럼 단계별 미로, 무작위 미로의 재현성·완전 미로 성질·통로 폭, yaml 왕복, 공 통과 검사."""

import dataclasses
import math

import pytest

from twintilt.sim.maze_gen import (
    MIN_PASSAGE_M,
    STAGES,
    curriculum_maze,
    curriculum_path,
    is_solvable,
    maze_to_yaml,
    path_length_m,
    random_maze,
    save_maze,
    start_along_path,
)
from twintilt.sim.maze_model import build_model, load_maze

REAL = curriculum_maze(3)
GRIDS = [(5, 5), (6, 6), (5, 6)]
SEEDS = range(20)


def _crosses(a, b):
    """선분 a, b가 서로 교차하는지 (끝점이 닿는 경우 제외)."""

    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    p1, p2 = a[:2], a[2:]
    q1, q2 = b[:2], b[2:]
    return (
        orient(p1, p2, q1) * orient(p1, p2, q2) < 0
        and orient(q1, q2, p1) * orient(q1, q2, p2) < 0
    )


def _inside_board(maze):
    hx, hy = maze.board_size_m[0] / 2, maze.board_size_m[1] / 2
    pts = [maze.start_m, maze.exit_m]
    for w in maze.walls_m:
        pts += [w[:2], w[2:]]
    return all(abs(x) <= hx + 1e-9 and abs(y) <= hy + 1e-9 for x, y in pts)


@pytest.mark.parametrize("stage", STAGES)
def test_every_stage_builds_and_is_solvable(stage):
    maze = curriculum_maze(stage, seed=0)
    assert _inside_board(maze)
    assert is_solvable(maze)
    build_model(maze)


@pytest.mark.parametrize("stage", STAGES)
def test_stage_shares_physical_values_with_real(stage):
    maze = curriculum_maze(stage, seed=0)
    for f in (
        "board_size_m",
        "outer_wall_height_m",
        "inner_wall_height_m",
        "wall_thickness_m",
        "ball_radius_m",
        "ball_mass_kg",
        "exit_radius_m",
    ):
        assert getattr(maze, f) == getattr(REAL, f), f


def test_stage1_empty_board_same_start_exit_as_real():
    maze = curriculum_maze(1)
    assert maze.walls_m == []
    assert (maze.start_m, maze.exit_m) == (REAL.start_m, REAL.exit_m)


def test_stage2_single_wall_from_left_blocks_straight_line():
    maze = curriculum_maze(2)
    assert len(maze.walls_m) == 1
    wall = maze.walls_m[0]
    assert wall[0] == -maze.board_size_m[0] / 2  # 왼쪽 외벽에 붙음
    assert wall[1] == wall[3]  # 가로 벽
    # 출발점과 출구가 벽 양쪽에 있어 직선으로는 갈 수 없다
    assert _crosses((*maze.start_m, *maze.exit_m), wall)
    # 벽 끝과 오른쪽 외벽 사이 빈 폭이 공보다 충분히 넓다
    gap = maze.board_size_m[0] / 2 - wall[2] - maze.wall_thickness_m / 2
    assert gap > 2 * (2 * maze.ball_radius_m)


@pytest.mark.parametrize("stage", [1, 2])
def test_committed_curriculum_yaml_matches_generator(stage):
    """configs/mazes/의 yaml이 생성기 결과와 같아야 한다 (다르면 --write로 다시 쓴다)."""
    assert load_maze(curriculum_path(stage)) == curriculum_maze(stage)


def test_stage4_needs_seed_and_bad_stage_raises():
    with pytest.raises(ValueError):
        curriculum_maze(4)
    for bad in (0, 5):
        with pytest.raises(ValueError):
            curriculum_maze(bad)


def test_random_same_seed_same_maze_and_seeds_differ():
    assert random_maze(7) == random_maze(7)
    assert len({tuple(random_maze(s).walls_m) for s in SEEDS}) > len(SEEDS) // 2


@pytest.mark.parametrize("grid", GRIDS)
def test_random_maze_is_perfect_and_solvable(grid):
    rows, cols = grid
    for seed in SEEDS:
        maze = random_maze(seed, grid)
        cw, ch = maze.board_size_m[0] / cols, maze.board_size_m[1] / rows
        assert _inside_board(maze)
        assert is_solvable(maze), maze.name
        # 완전 미로: 칸 사이 경계 중 (칸 수 - 1)개만 열려 있다.
        # 세로 벽 길이는 ch의 배수, 가로 벽 길이는 cw의 배수다
        closed = 0
        for x1, y1, x2, y2 in maze.walls_m:
            assert x1 == x2 or y1 == y2
            closed += round(abs(y2 - y1) / ch) if x1 == x2 else round(abs(x2 - x1) / cw)
        interior = rows * (cols - 1) + cols * (rows - 1)
        assert interior - closed == rows * cols - 1, maze.name
        # 출구는 구석 칸 가운데
        assert abs(abs(maze.exit_m[0]) - (maze.board_size_m[0] / 2 - cw / 2)) < 1e-4
        assert abs(abs(maze.exit_m[1]) - (maze.board_size_m[1] / 2 - ch / 2)) < 1e-4


def test_random_grid_too_fine_is_rejected():
    with pytest.raises(ValueError, match="통로"):
        random_maze(0, (7, 7))
    rows, cols = 6, 6
    assert min(0.300 / cols, 0.293 / rows) - 0.003 >= MIN_PASSAGE_M


@pytest.mark.parametrize(
    "maze", [curriculum_maze(2), random_maze(3), REAL], ids=["l", "random", "real"]
)
def test_yaml_round_trip(tmp_path, maze):
    path = save_maze(maze, tmp_path / "m.yaml", header="시험")
    assert load_maze(path) == maze
    assert maze_to_yaml(load_maze(path)).splitlines()[0] == f"name: {maze.name}"


def test_is_solvable_detects_blocked_and_narrow_passages():
    base = curriculum_maze(1)
    # 판을 완전히 가르는 벽
    blocked = dataclasses.replace(base, walls_m=[(-0.150, 0.0, 0.150, 0.0)])
    assert not is_solvable(blocked)

    def gap_maze(gap_m):
        # 오른쪽 외벽 쪽에 벽 면 사이 gap_m만 남긴 벽
        end_x = 0.150 - gap_m - base.wall_thickness_m / 2
        return dataclasses.replace(base, walls_m=[(-0.150, 0.0, end_x, 0.0)])

    assert not is_solvable(gap_maze(0.0394))  # 39.5 mm보다 좁으면 막힌다
    assert is_solvable(gap_maze(0.040))  # 공 지름과 같은 폭은 지나간다
    assert is_solvable(gap_maze(0.0405))  # 실제 미로의 가장 좁은 통로와 같은 폭
    # 출발점이 벽 안에 있으면 실패
    assert not is_solvable(dataclasses.replace(blocked, start_m=(0.0, 0.0)))


FRACTIONS = [0.1, 0.25, 0.5, 0.75]


@pytest.mark.parametrize("stage", [2, 3])
def test_start_along_path_follows_path_distance(stage):
    """f 지점에서 출발하면 출구까지 경로 거리가 원래의 약 f배이고, 공이 벽에 닿지 않는다."""
    maze = curriculum_maze(stage)
    total = path_length_m(maze)
    prev = 0.0
    for f, start in zip(FRACTIONS, start_along_path(maze, FRACTIONS)):
        moved = dataclasses.replace(maze, start_m=start)
        d = path_length_m(moved)
        assert abs(d - f * total) < 0.004, (f, d, f * total)
        assert d > prev  # f가 커질수록 출구에서 멀어진다
        prev = d
        assert is_solvable(moved)
        # 출구 원 밖이고, 공 표면이 벽 면에서 떨어져 있다 (노이즈 ±3 mm를 줄 여유)
        assert math.dist(start, maze.exit_m) > maze.exit_radius_m
        assert _ball_gap_m(moved, start) > 0.003


def test_start_along_path_full_fraction_is_original_start():
    maze = curriculum_maze(3)
    assert start_along_path(maze, [1.0]) == [maze.start_m]
    assert curriculum_maze(3, start_fraction=1.0) == maze


def test_curriculum_maze_start_fraction_moves_only_start():
    real = curriculum_maze(3)
    moved = curriculum_maze(3, start_fraction=0.5)
    assert moved.start_m == start_along_path(real, [0.5])[0]
    assert dataclasses.replace(moved, start_m=real.start_m) == real


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5])
def test_start_fraction_out_of_range_raises(bad):
    with pytest.raises(ValueError):
        start_along_path(curriculum_maze(3), [bad])


def test_start_fraction_inside_exit_circle_raises():
    with pytest.raises(ValueError, match="출구"):
        start_along_path(curriculum_maze(1), [0.01])


def _ball_gap_m(maze, p):
    """공 중심을 p에 둘 때 공 표면과 가장 가까운 벽 면 사이 거리."""

    def seg_dist(seg):
        x1, y1, x2, y2 = seg
        dx, dy = x2 - x1, y2 - y1
        t = max(
            0.0, min(1.0, ((p[0] - x1) * dx + (p[1] - y1) * dy) / (dx * dx + dy * dy))
        )
        return math.hypot(p[0] - x1 - t * dx, p[1] - y1 - t * dy)

    walls = [*maze.outer_walls_m(), *maze.walls_m]
    return (
        min(seg_dist(w) for w in walls) - maze.wall_thickness_m / 2 - maze.ball_radius_m
    )
