#!/usr/bin/env python3
"""E-03 실물 그림: v2, v3 그대로, v3 행동 크기 0.45 (각 10회)의 흔들림과 공 경로.

docs/experiments/data/E-03_real/의 run_real 기록(episodes.csv, epNNN_steps.csv)을 읽는다.
흔들림 값은 모두 공이 구르기 시작한 뒤만 계산한다. 흔들림 폭은 IMU 기울기에서 0.5초 이동 평균을 뺀 표준편차다.

예: python scripts/plot_e03_real.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Circle, Rectangle

from twintilt.sim.maze_model import REPO_ROOT

FIGURES = REPO_ROOT / "analysis" / "figures"
DATA = REPO_ROOT / "docs" / "experiments" / "data" / "E-03_real"
MAZE = REPO_ROOT / "configs" / "mazes" / "real.yaml"
CONDITIONS = (
    ("v2", "v2_s0", "#f47230"),
    ("v3 그대로", "v3_s5", "#257de0"),
    ("v3 0.45", "v3_s5_a045", "#12876f"),
)
INK, SUB, GRID = "#191919", "#666666", "#e4e4e4"
STEP_SEC = 0.05
ROLLING_MMPS = 30.0  # 이보다 빨라지면 공이 구르기 시작한 것으로 본다
MIN_TURN_DEG = 0.05  # 이보다 작은 목표 변화는 방향 전환으로 세지 않는다
COLUMNS = ("target_roll", "imu_pitch", "imu_roll", "ball_x", "ball_y")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def load_steps(path: Path) -> tuple[dict[str, np.ndarray], int]:
    """스텝 기록과 공이 구르기 시작한 스텝 번호."""
    rows = read_csv(path)
    data = {
        key: np.array([float(row[key] or "nan") for row in rows])
        for key in (*COLUMNS, "ball_vx", "ball_vy")
    }
    speed = np.hypot(data["ball_vx"], data["ball_vy"])
    return data, int(np.argmax(speed > ROLLING_MMPS))


def turns_per_sec(target: np.ndarray) -> float:
    change = np.diff(target)
    sign = np.sign(np.where(np.abs(change) < MIN_TURN_DEG, 0, change))
    sign = sign[sign != 0]
    return float(np.sum(sign[1:] != sign[:-1]) / (len(change) * STEP_SEC))


def shake(tilt: np.ndarray) -> float:
    mean = np.convolve(np.pad(tilt, (5, 5), "edge"), np.ones(11) / 11, "valid")
    return float((tilt - mean).std())


def measure(folder: Path) -> tuple[list[tuple[dict, int]], list[dict[str, float]]]:
    logs, metrics = [], []
    for row in read_csv(folder / "episodes.csv"):
        data, start = load_steps(folder / f"ep{int(row['episode']):03d}_steps.csv")
        pitch, roll = data["imu_pitch"][start:], data["imu_roll"][start:]
        logs.append((data, start))
        metrics.append(
            {
                "ok": float(row["success"]),
                "time": float(row["duration_sec"]),
                "wait": start * STEP_SEC,
                "move": float(np.hypot(np.diff(pitch), np.diff(roll)).mean()),
                "roll": shake(roll),
                "pitch": shake(pitch),
                "turn": turns_per_sec(data["target_roll"][start:]),
                "speed": float(
                    np.nanmax(np.hypot(data["ball_vx"], data["ball_vy"])) / 1000
                ),
            }
        )
    return logs, metrics


def mean(metrics: list[dict[str, float]], key: str) -> float:
    return float(np.mean([m[key] for m in metrics]))


def finish(fig, name: str, title: str, subtitle: str, note: str) -> None:
    fig.text(0.02, 0.97, title, fontsize=15, weight="bold", va="top")
    fig.text(0.02, 0.915, subtitle, fontsize=10.5, color=SUB, va="top")
    fig.text(0.02, 0.015, note, fontsize=9, color=SUB, va="bottom")
    fig.savefig(FIGURES / name, dpi=130, facecolor="white")
    plt.close(fig)
    print(f"저장: {FIGURES / name}")


def plot_summary(metrics: dict[str, list[dict[str, float]]]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6))
    fig.subplots_adjust(0.09, 0.09, 0.97, 0.79, wspace=0.42, hspace=0.5)
    panels = (
        ("ok", "성공 (10번 중)", "{:.0f}번"),
        ("time", "걸린 시간 [초]", "{:.1f}초"),
        ("move", "판 움직임 [°/스텝]", "{:.2f}°"),
        ("roll", "roll 흔들림 폭 [°]", "{:.2f}°"),
        ("pitch", "pitch 흔들림 폭 [°]", "{:.2f}°"),
        ("turn", "roll 방향 전환 [번/초]", "{:.1f}번"),
    )
    for ax, (key, title, fmt) in zip(axes.flat, panels, strict=True):
        ends = []
        for y, (name, _, color) in enumerate(CONDITIONS):
            values = np.array([m[key] for m in metrics[name]])
            value = values.sum() if key == "ok" else values.mean()
            ax.barh(y, value, 0.5, color=color)
            if key != "ok":
                ax.plot(
                    values, np.full(len(values), y), "o", ms=4, color=INK, alpha=0.45
                )
            ends.append(value if key == "ok" else values.max())
            ax.annotate(
                fmt.format(value),
                (ends[-1], y),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                weight="bold",
            )
        ax.set(xlim=(0, max(ends) * 1.25), ylim=(2.6, -0.6), xticks=[])
        ax.set_yticks(range(3), [c[0] for c in CONDITIONS])
        ax.tick_params(axis="y", labelcolor=INK, length=0)
        ax.set_title(title, loc="left", fontsize=11.5)
    finish(
        fig,
        "E-03_real_summary.png",
        "성공은 셋 다 10번 중 10번, 0.45는 흔들림 폭이 v3 그대로의 절반 아래",
        "실물 10번씩. 막대와 숫자는 평균, 점은 한 번 한 번의 값. 성공 외에는 작을수록 좋다",
        "걸린 시간에는 출발을 기다린 시간도 들어간다. v2는 시드 0 (12.21), v3는 시드 5 (12.22).",
    )


def plot_roll(logs, metrics) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.4), sharex=True, sharey=True)
    fig.subplots_adjust(0.075, 0.115, 0.98, 0.83, hspace=0.38)
    for ax, (name, _, color) in zip(axes, CONDITIONS, strict=True):
        average = mean(metrics[name], "turn")
        # 방향 전환 횟수가 평균에 가장 가까운 시도를 대표로 그린다
        pick = int(np.argmin([abs(m["turn"] - average) for m in metrics[name]]))
        data, start = logs[name][pick]
        roll = data["imu_roll"][start:]
        ax.plot(np.arange(len(roll)) * STEP_SEC, roll, color=color, lw=2)
        ax.grid(axis="y")
        width = mean(metrics[name], "roll")
        ax.set_title(
            f"{name}: 흔들림 폭 {width:.2f}°, 방향 전환 초당 {average:.1f}번 (10번 평균)."
            f" 그림은 {pick + 1}번째 시도",
            loc="left",
            fontsize=11.5,
        )
        ax.set(xlim=(0, 8), ylim=(-7, 7), yticks=[-6, -3, 0, 3, 6], ylabel="roll [°]")
    axes[-1].set_xlabel("공이 구르기 시작한 뒤 시간 [초]")
    finish(
        fig,
        "E-03_real_roll.png",
        "행동을 0.45로 줄이면 판의 잔떨림이 크게 줄어든다",
        "판에 단 IMU로 잰 실제 roll 기울기. 선이 매끄러울수록 덜 흔들린다",
        "방향 전환 횟수가 10번 평균에 가장 가까운 시도를 하나씩 골랐다.",
    )


def plot_paths(logs, metrics) -> None:
    maze = yaml.safe_load(MAZE.read_text(encoding="utf-8"))
    width, height = (1000 * v for v in maze["board_size_m"])
    exit_mm = [1000 * v for v in maze["exit_m"]]
    fig, axes = plt.subplots(1, 3, figsize=(12, 5.3))
    fig.subplots_adjust(0.02, 0.09, 0.98, 0.76, wspace=0.06)
    for ax, (name, _, color) in zip(axes, CONDITIONS, strict=True):
        corner = (-width / 2, -height / 2)
        ax.add_patch(Rectangle(corner, width, height, fc="#fafafa", ec=INK, lw=2.5))
        for x0, y0, x1, y1 in (1000 * np.array(w) for w in maze["walls_m"]):
            ax.plot([x0, x1], [y0, y1], color="#9a9a9a", lw=2.5)
        radius = 1000 * maze["exit_radius_m"]
        ax.add_patch(Circle(exit_mm, radius, fc="none", ec=INK, lw=1.5, ls="--"))
        for data, _ in logs[name]:
            ax.plot(data["ball_x"], data["ball_y"], color=color, lw=1.3, alpha=0.55)
        ax.text(1000 * maze["start_m"][0], 152, "출발", ha="center", weight="bold")
        ax.text(exit_mm[0], -152, "출구", ha="center", va="top", weight="bold")
        ax.set(xlim=(-155, 155), ylim=(-168, 168), aspect="equal")
        ax.axis("off")
        wins = sum(m["ok"] for m in metrics[name])
        ax.set_title(f"{name}: {wins:.0f} / {len(metrics[name])} 성공", weight="bold")
    finish(
        fig,
        "E-03_real_paths.png",
        "세 조건 모두 10번 다 출구에 도착했다",
        "실물에서 카메라로 잰 공 중심의 경로. 선 하나가 한 번의 시도다",
        "미로 벽은 실측 좌표(configs/mazes/real.yaml). 점선 원은 출구 구멍.",
    )


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "NanumGothic",
            "font.size": 11,
            "axes.unicode_minus": False,
            "text.color": INK,
            "axes.labelcolor": SUB,
            "xtick.color": SUB,
            "ytick.color": SUB,
            "axes.edgecolor": GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "ytick.left": False,
            "grid.color": GRID,
            "axes.axisbelow": True,
        }
    )
    logs, metrics = {}, {}
    for name, folder, _ in CONDITIONS:
        logs[name], metrics[name] = measure(DATA / folder)
        values = {k: round(mean(metrics[name], k), 2) for k in metrics[name][0]}
        print(name, len(logs[name]), values)
    plot_summary(metrics)
    plot_roll(logs, metrics)
    plot_paths(logs, metrics)


if __name__ == "__main__":
    main()
