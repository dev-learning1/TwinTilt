"""커리큘럼 단계별 미로와 무작위 미로를 만든다 (기능 3).

- 미로 데이터 형식: docs/obs_spec.md 2절. 만든 미로는 load_maze()로 읽는 yaml과 같은 Maze다.
- 판 크기, 벽 높이·두께, 공 규격은 configs/mazes/real.yaml 값을 그대로 쓴다. 물리 값을 한 곳에서만 관리하기 위해서다.
- 커리큘럼 단계 (계획서, 번호는 1부터. 파일 이름 curriculum_<번호>_<이름>.yaml과 같다)
    1. 벽 없는 판: 출발점·출구는 실제 미로와 같다
    2. L자 경로: 왼쪽 외벽에서 뻗은 가로 벽 1개. 공은 오른쪽으로 벽 끝을 돌아 내려간 뒤 왼쪽 아래 출구로 간다
    3. 실제 미로: configs/mazes/real.yaml. 출발점을 출구 쪽으로 당겨(start_fraction < 1) 쉽게 시작하고,
       커리큘럼 스케줄러가 비율을 1(원래 출발점)까지 올린다. 2단계(벽 1개)와 3단계(벽 16개, 통로 40.5 mm) 사이가 크기 때문이다
    4. 무작위 미로: 칸 격자 위의 완전 미로(DFS). 출구는 구석 칸, 출발점은 출구에서 가장 먼 칸이다
- 단계 1·2의 yaml은 `python -m twintilt.sim.maze_gen --write`로 다시 쓴다. yaml을 손으로 고치지 않는다.
- 모양을 바꾸면 ENV_VERSION을 올린다 (CONVENTIONS.md 7.4절).
"""

from __future__ import annotations

import argparse
import dataclasses
import heapq
import math
import random
import sys
from collections import deque
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from twintilt.sim.maze_model import REPO_ROOT, Maze, load_maze

MAZE_DIR = REPO_ROOT / "configs" / "mazes"
REAL_MAZE = MAZE_DIR / "real.yaml"

STAGE_NAMES = {1: "empty", 2: "l", 3: "real", 4: "random"}
STAGES = tuple(STAGE_NAMES)  # (1, 2, 3, 4)

# 단계 2: 왼쪽 외벽에서 판 가운데(y=0)를 가로질러 x=0.060 m까지 뻗은 벽.
# 오른쪽 외벽 안쪽 면까지 빈 폭은 0.150 - 0.060 - 0.0015 = 88.5 mm (공 지름 40 mm의 2배 이상).
L_WALL_Y_M = 0.0
L_WALL_END_X_M = 0.060

# 무작위 미로 격자. 통로 폭(칸 크기 - 벽 두께)이 이 값보다 좁으면 거절한다.
# 실제 미로에서 공이 지나가는 가장 좁은 통로가 40.5 mm다 (obs_spec 2절).
DEFAULT_GRID = (5, 5)  # (행, 열): 통로 약 55.6 × 57.0 mm
MIN_PASSAGE_M = 0.0405

COORD_DECIMALS = 4  # yaml과 같은 0.1 mm 단위. 메모리의 Maze와 저장한 yaml이 같도록 생성할 때부터 반올림한다


def base_maze() -> Maze:
    """물리 값(판·벽·공)을 가져올 기준 미로 (real.yaml)."""
    return load_maze(REAL_MAZE)


def empty_maze(base: Maze | None = None) -> Maze:
    """단계 1: 벽 없는 판."""
    base = base or base_maze()
    return dataclasses.replace(base, name="curriculum_1_empty", walls_m=[])


def l_maze(base: Maze | None = None) -> Maze:
    """단계 2: 왼쪽 외벽에서 뻗은 가로 벽 1개로 만든 L자 경로."""
    base = base or base_maze()
    hx = base.board_size_m[0] / 2
    wall = (-hx, L_WALL_Y_M, L_WALL_END_X_M, L_WALL_Y_M)
    return dataclasses.replace(base, name="curriculum_2_l", walls_m=[_round_seg(wall)])


def random_maze(
    seed: int,
    grid: tuple[int, int] = DEFAULT_GRID,
    base: Maze | None = None,
) -> Maze:
    """단계 4: 칸 격자 위의 완전 미로(모든 칸이 이어지고 두 칸 사이 경로가 하나뿐).

    seed가 같으면 같은 미로가 나온다. 출구는 seed로 고른 구석 칸의 가운데,
    출발점은 칸 그래프에서 출구로부터 가장 먼 칸의 가운데다.
    """
    base = base or base_maze()
    rows, cols = grid
    if rows < 2 or cols < 2:
        raise ValueError(f"격자는 2×2 이상이어야 한다: {grid}")
    width, height = base.board_size_m
    cw, ch = width / cols, height / rows
    passage = min(cw, ch) - base.wall_thickness_m
    if passage < MIN_PASSAGE_M:
        raise ValueError(
            f"{rows}×{cols} 격자는 통로가 {passage * 1000:.1f} mm로 "
            f"최소 {MIN_PASSAGE_M * 1000:.1f} mm보다 좁다"
        )

    rng = random.Random(seed)
    # 칸 (r, c): r=0이 맨 아래 행, c=0이 맨 왼쪽 열
    exit_cell = rng.choice([(0, 0), (0, cols - 1), (rows - 1, 0), (rows - 1, cols - 1)])
    opened = _carve_dfs(rows, cols, exit_cell, rng)
    start_cell = _farthest_cell(rows, cols, opened, exit_cell)

    x0, y0 = -width / 2, -height / 2

    def center(cell):
        r, c = cell
        return round(x0 + (c + 0.5) * cw, COORD_DECIMALS), round(
            y0 + (r + 0.5) * ch, COORD_DECIMALS
        )

    walls: list[tuple[float, float, float, float]] = []
    # 세로 벽: 열 c와 c+1 사이 (x = x0 + (c+1)·cw). 아래에서 위로 이어진 조각을 하나로 합친다
    for c in range(cols - 1):
        x = x0 + (c + 1) * cw
        for r_from, r_to in _runs(
            [((r, c), (r, c + 1)) not in opened for r in range(rows)]
        ):
            walls.append(_round_seg((x, y0 + r_from * ch, x, y0 + r_to * ch)))
    # 가로 벽: 행 r와 r+1 사이 (y = y0 + (r+1)·ch). 왼쪽에서 오른쪽으로 이어진 조각을 하나로 합친다
    for r in range(rows - 1):
        y = y0 + (r + 1) * ch
        for c_from, c_to in _runs(
            [((r, c), (r + 1, c)) not in opened for c in range(cols)]
        ):
            walls.append(_round_seg((x0 + c_from * cw, y, x0 + c_to * cw, y)))

    return dataclasses.replace(
        base,
        name=f"random_{rows}x{cols}_seed{seed}",
        start_m=center(start_cell),
        exit_m=center(exit_cell),
        walls_m=walls,
    )


def curriculum_maze(
    stage: int,
    seed: int | None = None,
    grid: tuple[int, int] = DEFAULT_GRID,
    base: Maze | None = None,
    start_fraction: float = 1.0,
) -> Maze:
    """커리큘럼 단계(1~4)의 미로. 단계 4(무작위)는 seed가 필요하다.

    start_fraction < 1이면 출발점을 출구 쪽으로 당긴다 (start_along_path). 1이면 원래 start_m이다.
    3단계(실제 미로)를 출구 가까이에서 시작해 점점 원래 출발점으로 넓히는 데 쓴다.
    """
    if stage == 1:
        maze = empty_maze(base)
    elif stage == 2:
        maze = l_maze(base)
    elif stage == 3:
        maze = load_maze(REAL_MAZE)
    elif stage == 4:
        if seed is None:
            raise ValueError("단계 4(무작위 미로)는 seed가 필요하다")
        maze = random_maze(seed, grid, base)
    else:
        raise ValueError(f"커리큘럼 단계는 {STAGES[0]}~{STAGES[-1]}이다: {stage}")
    if start_fraction != 1.0:
        (start,) = start_along_path(maze, [start_fraction])
        maze = dataclasses.replace(maze, start_m=start)
    return maze


def start_along_path(
    maze: Maze, fractions: Sequence[float], band_m: float = 0.002
) -> list[tuple[float, float]]:
    """출구에서 출발점까지 미로 안 경로 거리의 비율 f 지점을 출발점 후보로 준다.

    - 경로 거리는 공 중심이 지나갈 수 있는 칸 위에서 8방향(대각선 √2) 최단 거리로 잰다
      (거리맵과 같은 이웃 방식, obs_spec 3.2.1절). 출구가 0, 원래 start_m이 d_start다.
    - f 지점은 경로 거리가 f·d_start(±band_m)인 칸 가운데 벽에서 가장 먼 칸(통로 가운데)이다.
      최단 경로 위의 점은 벽에 붙어 있어 출발점으로 쓰기 나쁘기 때문이다.
    - f = 1은 원래 start_m을 그대로 준다. 0 < f ≤ 1이어야 하고, 고른 점이 출구 원 안이면 거절한다.
    - 학습 중에는 미로마다 한 번 계산해 두고 쓴다 (실제 미로 약 1초).
    """
    for f in fractions:
        if not 0.0 < f <= 1.0:
            raise ValueError(f"start fraction은 0 < f ≤ 1이어야 한다: {f}")
    field = _PathField(maze)
    d_start = field.dist[field.cell(maze.start_m)]
    if not np.isfinite(d_start):
        raise ValueError(f"{maze.name}: 출발점에서 출구로 가는 길이 없다")
    out = []
    for f in fractions:
        if f == 1.0:
            out.append(maze.start_m)
            continue
        target = f * d_start
        mask = np.abs(field.dist - target) <= band_m
        mask &= field.exit_dist > maze.exit_radius_m
        if not mask.any():
            raise ValueError(f"{maze.name}: f={f} 지점이 출구 원 안이거나 없다")
        iy, ix = np.unravel_index(
            np.argmax(np.where(mask, field.clearance, -np.inf)), mask.shape
        )
        out.append(
            (
                round(float(field.xs[ix]), COORD_DECIMALS) + 0.0,
                round(float(field.ys[iy]), COORD_DECIMALS) + 0.0,
            )
        )
    return out


def path_length_m(maze: Maze) -> float:
    """출발점에서 출구까지 미로 안 경로 거리 [m] (start_along_path와 같은 방식). 길이 없으면 inf."""
    field = _PathField(maze)
    return float(field.dist[field.cell(maze.start_m)])


def is_solvable(
    maze: Maze, grid_m: float = 0.0005, tolerance_m: float = 0.00025
) -> bool:
    """공이 출발점에서 출구까지 벽에 막히지 않고 갈 수 있는지 격자로 검사한다.

    공 중심이 놓일 수 있는 칸은 모든 벽(외벽 포함) 중심선에서 (두께/2 + 공 반지름 - tolerance_m)
    이상 떨어진 칸이다. 기본값(격자 0.5 mm, 여유 0.25 mm)이면 벽 면 사이 폭이 40 mm(공 지름) 이상인
    통로는 반드시 지나가고, 39.5 mm보다 좁은 통로는 반드시 막힌다. 실제 미로의 가장 좁은 통로는 40.5 mm다.
    학습용 거리맵(B, C++)이 아니라 생성한 미로를 확인하는 검사다.
    """
    g = _Grid(maze, grid_m)
    free = g.wall_dist >= maze.wall_thickness_m / 2 + maze.ball_radius_m - tolerance_m
    start, goal = g.cell(maze.start_m), g.cell(maze.exit_m)
    if not free[start] or not free[goal]:
        return False
    seen = np.zeros_like(free)
    seen[start] = True
    queue = deque([start])
    ny, nx = free.shape
    while queue:
        y, x = queue.popleft()
        if (y, x) == goal:
            return True
        for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
            if 0 <= yy < ny and 0 <= xx < nx and free[yy, xx] and not seen[yy, xx]:
                seen[yy, xx] = True
                queue.append((yy, xx))
    return False


class _Grid:
    """판 안쪽을 grid_m 간격 칸으로 나누고, 칸마다 가장 가까운 벽(외벽 포함) 중심선까지 거리를 구한다."""

    def __init__(self, maze: Maze, grid_m: float):
        self.grid_m = grid_m
        self.hx, self.hy = maze.board_size_m[0] / 2, maze.board_size_m[1] / 2
        self.xs = np.arange(-self.hx + grid_m / 2, self.hx, grid_m)
        self.ys = np.arange(-self.hy + grid_m / 2, self.hy, grid_m)
        self.px, self.py = np.meshgrid(self.xs, self.ys)  # [y, x]
        self.wall_dist = np.full(self.px.shape, np.inf)
        for seg in [*maze.outer_walls_m(), *maze.walls_m]:
            self.wall_dist = np.minimum(
                self.wall_dist, _dist_to_segment(self.px, self.py, seg)
            )

    def cell(self, p) -> tuple[int, int]:
        g = self.grid_m
        ix = int(np.clip(round((p[0] + self.hx - g / 2) / g), 0, len(self.xs) - 1))
        iy = int(np.clip(round((p[1] + self.hy - g / 2) / g), 0, len(self.ys) - 1))
        return iy, ix


class _PathField(_Grid):
    """출구에서 각 칸까지 미로 안 경로 거리(8방향 Dijkstra)와 공이 벽에 닿지 않는 여유 거리.

    격자 1 mm, 여유 0.5 mm: 40.5 mm 통로에서 공 중심이 지나갈 수 있는 띠가 2 mm라 격자가 놓치지 않는다.
    """

    def __init__(self, maze: Maze, grid_m: float = 0.001, tolerance_m: float = 0.0005):
        super().__init__(maze, grid_m)
        touch = maze.wall_thickness_m / 2 + maze.ball_radius_m
        free = self.wall_dist >= touch - tolerance_m
        self.clearance = self.wall_dist - touch  # 공 표면과 가장 가까운 벽 면 사이 [m]
        self.exit_dist = np.hypot(self.px - maze.exit_m[0], self.py - maze.exit_m[1])
        self.dist = np.full(free.shape, np.inf)
        goal = self.cell(maze.exit_m)
        if not free[goal]:
            return
        ny, nx = free.shape
        diag = grid_m * math.sqrt(2)
        steps = [
            (dy, dx, diag if dy and dx else grid_m)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
            if dy or dx
        ]
        dist = self.dist
        dist[goal] = 0.0
        heap = [(0.0, goal[0], goal[1])]
        while heap:
            d, y, x = heapq.heappop(heap)
            if d > dist[y, x]:
                continue
            for dy, dx, cost in steps:
                yy, xx = y + dy, x + dx
                if not (0 <= yy < ny and 0 <= xx < nx) or not free[yy, xx]:
                    continue
                # 대각선은 옆 두 칸이 모두 비어 있을 때만 (벽 모서리를 뚫고 지나가지 않게)
                if dy and dx and not (free[y, xx] and free[yy, x]):
                    continue
                nd = d + cost
                if nd < dist[yy, xx]:
                    dist[yy, xx] = nd
                    heapq.heappush(heap, (nd, yy, xx))


def maze_to_yaml(maze: Maze, header: str = "") -> str:
    """Maze를 obs_spec 2절 형식의 yaml 문자열로 만든다 (real.yaml과 같은 키 순서)."""

    def f(v: float) -> str:
        return f"{v:.{COORD_DECIMALS}f}"

    lines = [f"# {line}" if line else "#" for line in header.splitlines()]
    if lines:
        lines.append("")
    lines += [
        f"name: {maze.name}",
        f"board_size_m: [{maze.board_size_m[0]:.3f}, {maze.board_size_m[1]:.3f}]",
        f"outer_wall_height_m: {maze.outer_wall_height_m:.3f}",
        f"inner_wall_height_m: {maze.inner_wall_height_m:.3f}",
        f"wall_thickness_m: {maze.wall_thickness_m:.3f}",
        f"ball_radius_m: {maze.ball_radius_m:.3f}",
        f"ball_mass_kg: {maze.ball_mass_kg:.4f}",
        f"start_m: [{f(maze.start_m[0])}, {f(maze.start_m[1])}]",
        f"exit_m: [{f(maze.exit_m[0])}, {f(maze.exit_m[1])}]",
        f"exit_radius_m: {maze.exit_radius_m:.3f}",
    ]
    if maze.walls_m:
        lines.append(
            f"walls_m:  # 내부 벽 선분 [x1, y1, x2, y2] (벽 중심선). {len(maze.walls_m)}개"
        )
        lines += [f"  - [{', '.join(f(v) for v in w)}]" for w in maze.walls_m]
    else:
        lines.append("walls_m: []")
    return "\n".join(lines) + "\n"


def save_maze(maze: Maze, path: str | Path, header: str = "") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(maze_to_yaml(maze, header), encoding="utf-8")
    return path


CURRICULUM_HEADERS = {
    1: "커리큘럼 단계 1: 벽 없는 판. 출발점·출구는 real.yaml과 같다",
    2: (
        "커리큘럼 단계 2: L자 경로. 왼쪽 외벽에서 판 가운데(y=0)를 가로질러 x=0.060 m까지 뻗은 벽 1개.\n"
        "공은 오른쪽 위 출발점에서 벽 끝(오른쪽 외벽까지 빈 폭 88.5 mm)을 돌아 내려간 뒤 왼쪽 아래 출구로 간다"
    ),
}
GENERATED_NOTE = (
    "twintilt/sim/maze_gen.py가 만든 파일이다 (python -m twintilt.sim.maze_gen --write). 손으로 고치지 않는다.\n"
    "형식: docs/obs_spec.md 2절. 판·벽·공 값은 real.yaml에서 가져온다. 값을 바꾸면 ENV_VERSION을 올린다."
)


def curriculum_path(stage: int) -> Path:
    return MAZE_DIR / f"curriculum_{stage}_{STAGE_NAMES[stage]}.yaml"


def write_curriculum_files() -> list[Path]:
    """고정된 커리큘럼 미로(단계 1·2)의 yaml을 configs/mazes/에 쓴다."""
    return [
        save_maze(
            curriculum_maze(stage),
            curriculum_path(stage),
            f"{CURRICULUM_HEADERS[stage]}\n{GENERATED_NOTE}",
        )
        for stage in (1, 2)
    ]


def _carve_dfs(rows, cols, start, rng) -> set:
    """반복형 DFS(재귀 백트래킹)로 연 칸 사이 통로 집합. 통로는 (작은 칸, 큰 칸) 순서로 저장한다."""
    opened = set()
    visited = {start}
    stack = [start]
    while stack:
        r, c = stack[-1]
        nbrs = [
            (rr, cc)
            for rr, cc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1))
            if 0 <= rr < rows and 0 <= cc < cols and (rr, cc) not in visited
        ]
        if not nbrs:
            stack.pop()
            continue
        nxt = rng.choice(nbrs)
        opened.add(tuple(sorted(((r, c), nxt))))
        visited.add(nxt)
        stack.append(nxt)
    return opened


def _farthest_cell(rows, cols, opened, origin):
    """칸 그래프에서 origin으로부터 걸음 수가 가장 먼 칸 (같으면 먼저 찾은 칸)."""
    dist = {origin: 0}
    queue = deque([origin])
    far = origin
    while queue:
        cur = queue.popleft()
        if dist[cur] > dist[far]:
            far = cur
        r, c = cur
        for nxt in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if nxt not in dist and tuple(sorted((cur, nxt))) in opened:
                dist[nxt] = dist[cur] + 1
                queue.append(nxt)
    return far


def _runs(flags: list[bool]) -> list[tuple[int, int]]:
    """True가 이어진 구간 [시작, 끝) 목록."""
    runs, begin = [], None
    for i, flag in enumerate([*flags, False]):
        if flag and begin is None:
            begin = i
        elif not flag and begin is not None:
            runs.append((begin, i))
            begin = None
    return runs


def _round_seg(seg) -> tuple[float, float, float, float]:
    return tuple(round(v, COORD_DECIMALS) + 0.0 for v in seg)  # + 0.0: -0.0 없애기


def _dist_to_segment(px, py, seg):
    x1, y1, x2, y2 = seg
    dx, dy = x2 - x1, y2 - y1
    t = np.clip(((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
    return np.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _parse_grid(text: str) -> tuple[int, int]:
    rows, cols = text.lower().split("x")
    return int(rows), int(cols)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="커리큘럼·무작위 미로 yaml 만들기 (docs/obs_spec.md 2절)"
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="커리큘럼 단계 1·2 yaml을 configs/mazes/에 다시 쓴다",
    )
    parser.add_argument(
        "--random", type=int, metavar="SEED", help="이 seed로 무작위 미로를 만든다"
    )
    parser.add_argument(
        "--grid",
        type=_parse_grid,
        default=DEFAULT_GRID,
        help="무작위 미로 격자 '행x열' (기본 5x5)",
    )
    parser.add_argument(
        "--out", type=Path, help="무작위 미로를 저장할 경로 (없으면 화면에 출력)"
    )
    args = parser.parse_args(argv)

    if not args.write and args.random is None:
        parser.error("--write 또는 --random SEED 중 하나는 필요하다")
    if args.write:
        for path in write_curriculum_files():
            print(f"썼음: {path.relative_to(REPO_ROOT)}")
    if args.random is not None:
        maze = random_maze(args.random, args.grid)
        header = f"무작위 미로 (커리큘럼 단계 4): seed {args.random}, 격자 {args.grid[0]}x{args.grid[1]}\n{GENERATED_NOTE}"
        if args.out:
            print(f"썼음: {save_maze(maze, args.out, header)}")
        else:
            sys.stdout.write(maze_to_yaml(maze, header))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
