#!/usr/bin/env python3
"""실물 공 추적 시험 기록(tilt_speed go --ball)을 그림과 요약으로 본다.

    python scripts/plot_ball_tilt.py rows.csv [--maze configs/mazes/real.yaml] [--out rows.png]

그림 세 칸:
- 판 기울기: 명령(cmd_pitch·cmd_roll), 카메라(cam_a·cam_b), IMU(imu_pitch_f·imu_roll_f, --imu로 시험했을 때) [°]
- 공 위치 x·y [mm]: 칼만 추정(선)과 측정(점, 카메라 프레임마다 하나)
- 판 위에서 본 공 경로 (추정, 색 = 시각)와 미로 벽·출구

표준 출력에는 카메라 프레임 수, 공을 잰 비율, 측정이 끊긴 가장 긴 구간, 공을 놓친 시간을 쓴다.
CSV는 제어 주기(8 ms)마다 한 행이라 같은 카메라 프레임이 여러 행에 이어진다: ball_frame으로 한 프레임씩 고른다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle, Rectangle

from twintilt.sim.maze_model import load_maze

KOREAN_FONTS = ("NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "Malgun Gothic")
_installed = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update(
    {
        "font.family": next(
            (f for f in KOREAN_FONTS if f in _installed), "DejaVu Sans"
        ),
        "font.size": 10,
        "axes.grid": True,
        "grid.color": "#e7e7e7",
        "axes.unicode_minus": False,
    }
)

STATUS_UPDATED = 3  # FrameResult::Status::kUpdated


def load(path: Path) -> dict[str, np.ndarray]:
    header = path.open(encoding="utf-8").readline().strip().split(",")
    data = np.genfromtxt(path, delimiter=",", skip_header=1, ndmin=2)
    return {name: data[:, i] for i, name in enumerate(header)}


def per_frame(d: dict[str, np.ndarray]) -> np.ndarray:
    """카메라 프레임마다 첫 행의 번호 (ball_frame이 바뀌는 행)."""
    frame = d["ball_frame"]
    first = np.flatnonzero(np.diff(frame, prepend=-1) != 0)
    return first[frame[first] > 0]


def longest_run(mask: np.ndarray, t: np.ndarray) -> float:
    """mask가 연속으로 참인 가장 긴 구간의 길이 [s]."""
    best, start = 0.0, None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if (not m or i == len(mask) - 1) and start is not None:
            end = i if m else i - 1
            best = max(best, t[end] - t[start])
            start = None
    return best


def summarize(d: dict[str, np.ndarray]) -> None:
    t = d["t"]
    rows = per_frame(d)
    if len(rows) == 0:
        print(
            "공 추적 열이 없거나 프레임이 없습니다 (tilt_speed go --ball로 기록했는지 확인)"
        )
        return
    ft = t[rows]
    measured = d["ball_status"][rows] == STATUS_UPDATED
    fps = (len(rows) - 1) / (ft[-1] - ft[0]) if len(rows) > 1 else float("nan")
    print(f"기록 {t[-1] - t[0]:.1f} s, 카메라 프레임 {len(rows)}개 (약 {fps:.1f} fps)")
    print(
        f"공 위치를 잰 프레임 {measured.sum()}개 ({100 * measured.mean():.1f}%), 판 자세 없음 {int((d['ball_pose'][rows] == 0).sum())}개"
    )
    for code, name in ((0, "못 찾음"), (1, "판 밖"), (2, "변환 실패")):
        n = int((d["ball_status"][rows] == code).sum())
        if n:
            print(f"  {name}: {n}개")
    print(f"측정이 끊긴 가장 긴 구간 {1000 * longest_run(~measured, ft):.0f} ms")
    lost = np.isnan(d["ball_est_x"])
    print(
        f"공을 놓친 시간 (추정 없음) {lost.mean() * 100:.1f}%, 가장 긴 구간 {longest_run(lost, t):.2f} s"
    )
    speed = np.hypot(d["ball_est_vx"], d["ball_est_vy"])
    if np.isfinite(speed).any():
        print(f"추정 속도 최대 {np.nanmax(speed):.0f} mm/s")


def plot(d: dict[str, np.ndarray], maze_path: Path, out: Path) -> None:
    t = d["t"]
    fig = plt.figure(figsize=(13, 8), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=[1.6, 1])
    ax_tilt = fig.add_subplot(grid[0, 0])
    ax_pos = fig.add_subplot(grid[1, 0], sharex=ax_tilt)
    ax_board = fig.add_subplot(grid[:, 1])

    for name, style in (
        ("cmd_pitch", "k--"),
        ("cmd_roll", "k:"),
        ("cam_a", "C0-"),
        ("cam_b", "C1-"),
        ("imu_pitch_f", "C2-"),
        ("imu_roll_f", "C3-"),
    ):
        if name in d:
            ax_tilt.plot(t, d[name], style, lw=1.2, label=name)
    ax_tilt.set_ylabel("기울기 [°]")
    ax_tilt.set_title("판 기울기 (축 부호는 장치마다 다를 수 있다)")
    ax_tilt.legend(ncol=3, fontsize=8, loc="upper right")

    rows = per_frame(d)
    measured = rows[d["ball_status"][rows] == STATUS_UPDATED]
    for axis, color in (("x", "C0"), ("y", "C1")):
        ax_pos.plot(t, d[f"ball_est_{axis}"], color=color, lw=1.2, label=f"추정 {axis}")
        ax_pos.plot(
            t[measured],
            d[f"ball_meas_{axis}"][measured],
            ".",
            color=color,
            ms=3,
            alpha=0.6,
            label=f"측정 {axis}",
        )
    ax_pos.set_xlabel("시간 [s]")
    ax_pos.set_ylabel("공 위치 [mm]")
    ax_pos.set_title("공 위치 (판 좌표)")
    ax_pos.legend(ncol=4, fontsize=8, loc="upper right")

    maze = load_maze(maze_path)
    hx, hy = (v * 500 for v in maze.board_size_m)
    ax_board.add_patch(Rectangle((-hx, -hy), 2 * hx, 2 * hy, fill=False, ec="#9c9c9c"))
    for x1, y1, x2, y2 in [*maze.outer_walls_m(), *maze.walls_m]:
        ax_board.plot(
            [x1 * 1000, x2 * 1000],
            [y1 * 1000, y2 * 1000],
            color="#444444",
            lw=2.5,
            solid_capstyle="butt",
        )
    ax_board.add_patch(
        Circle(
            (maze.exit_m[0] * 1000, maze.exit_m[1] * 1000),
            maze.exit_radius_m * 1000,
            fc="#00b894",
            alpha=0.3,
        )
    )
    ok = np.isfinite(d["ball_est_x"])
    path = ax_board.scatter(
        d["ball_est_x"][ok], d["ball_est_y"][ok], c=t[ok], s=4, cmap="viridis"
    )
    fig.colorbar(path, ax=ax_board, label="시간 [s]", shrink=0.6)
    ax_board.set_aspect("equal")
    ax_board.set_xlabel("x [mm]")
    ax_board.set_ylabel("y [mm]")
    ax_board.set_title(f"공 경로 ({maze.name})")

    fig.savefig(out, dpi=120)
    print(f"그림: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("csv", type=Path)
    parser.add_argument("--maze", type=Path, default=Path("configs/mazes/real.yaml"))
    parser.add_argument("--out", type=Path, help="그림 파일 (기본: CSV 이름.png)")
    args = parser.parse_args()
    d = load(args.csv)
    if "ball_frame" not in d:
        sys.exit("ball_* 열이 없습니다: tilt_speed go --ball로 기록한 CSV를 주세요")
    summarize(d)
    plot(d, args.maze, args.out or args.csv.with_suffix(".png"))


if __name__ == "__main__":
    main()
