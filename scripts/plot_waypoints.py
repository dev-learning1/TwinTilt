"""미로 위 격자점마다 거리맵의 waypoint_dir 화살표를 그려 PNG로 저장한다 (docs/obs_spec.md 3.2.2절).

    python scripts/plot_waypoints.py                  # real.yaml, 5 mm 간격 → build/waypoints.png

벽을 가리키는 화살표(화살표 방향으로 --probe-mm 안에서 장애물 영역에 들어감)는 빨간색으로 그리고
개수를 출력한다. 장애물 영역 = 벽 중심선에서 (벽 두께/2 + 공 반지름) 안쪽.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from twintilt.sim.distance_map import make_distance_map
from twintilt.sim.maze_gen import REAL_MAZE, _Grid
from twintilt.sim.maze_model import REPO_ROOT, load_maze

CHECK_GRID_M = 0.0005  # 거리맵 기본 격자와 같다


def main() -> int:
    parser = argparse.ArgumentParser(description="waypoint_dir 화살표 그림")
    parser.add_argument("--maze", type=Path, default=REAL_MAZE)
    parser.add_argument("--step-mm", type=float, default=5.0, help="화살표 간격")
    parser.add_argument("--probe-mm", type=float, default=5.0, help="벽 검사 길이")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "build/waypoints.png")
    args = parser.parse_args()

    maze = load_maze(args.maze)
    distance_map = make_distance_map(maze)
    grid = _Grid(maze, CHECK_GRID_M)
    obstacle = grid.wall_dist < maze.wall_thickness_m / 2 + maze.ball_radius_m
    hx, hy = maze.board_size_m[0] / 2, maze.board_size_m[1] / 2
    step = args.step_mm / 1000

    points, dirs, hits = [], [], []
    for y in np.arange(-hy + step / 2, hy, step):
        for x in np.arange(-hx + step / 2, hx, step):
            if obstacle[grid.cell((x, y))]:
                continue
            direction = distance_map.query((x, y)).waypoint_dir
            # 출구를 지나친 곳까지 검사하지 않는다
            probe = min(
                args.probe_mm / 1000, np.hypot(x - maze.exit_m[0], y - maze.exit_m[1])
            )
            distances = np.arange(CHECK_GRID_M, probe, CHECK_GRID_M)
            points.append((x, y))
            dirs.append(direction)
            hits.append(
                any(obstacle[grid.cell((x, y) + d * direction)] for d in distances)
            )
    points, dirs, hits = np.array(points), np.array(dirs), np.array(hits)

    fig, ax = plt.subplots(figsize=(12, 12 * hy / hx), dpi=150)
    ax.imshow(
        obstacle,
        origin="lower",
        extent=(-hx, hx, -hy, hy),
        cmap="Greys",
        alpha=0.15,
        interpolation="nearest",
    )
    for x1, y1, x2, y2 in [*maze.outer_walls_m(), *maze.walls_m]:
        ax.plot([x1, x2], [y1, y2], color="black", linewidth=2)
    for mask, color in ((~hits, "tab:blue"), (hits, "tab:red")):
        ax.quiver(
            *points[mask].T,
            *(dirs[mask] * step * 0.8).T,
            color=color,
            angles="xy",
            scale_units="xy",
            scale=1,
            width=0.0012,
        )
    ax.plot(*maze.exit_m, "o", color="tab:green", markersize=8, label="exit")
    ax.plot(*maze.start_m, "o", color="tab:orange", markersize=8, label="start")
    ax.set_aspect("equal")
    ax.set_title(
        f"{maze.name}: waypoint_dir every {args.step_mm:g} mm, "
        f"red = enters obstacle within {args.probe_mm:g} mm ({hits.sum()}/{len(hits)})"
    )
    ax.legend(loc="upper left")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    print(f"화살표 {len(hits)}개 중 {args.probe_mm:g} mm 안에 장애물: {hits.sum()}개")
    for x, y in points[hits]:
        print(f"  ({x * 1000:7.1f}, {y * 1000:7.1f}) mm")
    print(f"저장: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
