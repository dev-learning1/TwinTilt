#!/usr/bin/env python3
"""E-03 그림: v3 PPO의 행동 평균 감점 없음과 0.1, 행동 크기 1.0과 0.45, MAPPO v3 비교.

docs/experiments/의 평가 json과 run_history.xlsx(MAPPO 최종 평가)를 읽는다.

예: python scripts/plot_e03_penalty.py
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from openpyxl import load_workbook
from plot_e03_sim import DATA, INK, finish, setup, summaries

BEST = {
    "none": DATA / "E-03_ppo_v3_best_dr.json",
    "ab01": DATA / "E-03_ppo_v3_ab01_best_dr.json",
}
EXTRA = DATA / "E-03_ppo_v3_ab01_extra.json"
HISTORY = DATA.parent / "run_history.xlsx"
COLORS = {"none": "#f47230", "ab01": "#257de0", "mappo": "#00b894"}
NAMES = {
    "none": "PPO 감점 없음 (12.22)",
    "ab01": "PPO 감점 0.1 (12.23)",
    "mappo": "MAPPO 감점 0.1 (B)",
}
# B가 12.23에 알려 준 시드 0~5 평균 [%]
MAPPO_REAL_MAZE = 100.0
MAPPO_RANDOM_MAZE_045 = 78.5


def mappo_random_maze() -> np.ndarray:
    """MAPPO v3의 4단계 최종 성공률 [%], 시드 0~5."""
    rows = load_workbook(HISTORY)["실행 기록"].iter_rows(values_only=True)
    column = next(rows).index("최종 성공률")
    name = "mappo/env-v3/mappo-curriculum-dr_s"
    found = sorted((r[0], r[column]) for r in rows if r[0] and r[0].startswith(name))
    return np.array([rate for _, rate in found]) * 100


def bars(ax, labels, series, fmt, width) -> None:
    """series: 방식 → 묶음마다 시드별 값. 값이 하나면 평균만 있는 것으로 보고 점을 찍지 않는다."""
    for j, (kind, groups) in enumerate(series.items()):
        for i, values in enumerate(groups):
            values = np.atleast_1d(values)
            x = i + (j - (len(series) - 1) / 2) * (width + 0.03)
            ax.bar(x, values.mean(), width, color=COLORS[kind])
            if len(values) > 1:
                offsets = np.linspace(-0.3, 0.3, len(values)) * width
                style = {"s": 22, "color": "white", "edgecolor": INK, "zorder": 3}
                ax.scatter(x + offsets, values, clip_on=False, **style)
            ax.annotate(
                fmt.format(values.mean()),
                (x, values.max()),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                weight="bold",
                fontsize=10,
            )
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.tick_params(axis="x", length=0, labelcolor=INK)


def add_legend(fig, kinds) -> None:
    handles = [Patch(color=COLORS[kind], label=NAMES[kind]) for kind in kinds]
    dot = Line2D([], [], ls="", marker="o", mfc="white", mec=INK, label="시드 하나")
    at = {"loc": "upper left", "bbox_to_anchor": (0.012, 0.865), "frameon": False}
    fig.legend(handles=[*handles, dot], ncol=4, **at)


def plot_effect(best, extra) -> None:
    def motion(kind, condition, key, scale=1):
        runs = extra[kind]["motion"][condition]
        return [np.array([run[key] for run in runs]) * scale]

    def tilt_change(kind):
        return [np.array([run["tilt_change_mean_deg"] for run in best[kind][3]])]

    panels = (
        (
            "행동 평균이 ±1을 벗어난 비율 [%]",
            "{:.0f}%",
            lambda k: motion(k, "dr", "outside", 100),
        ),
        (
            "roll 방향 전환 [초당 횟수]",
            "{:.1f}",
            lambda k: motion(k, "clean", "roll_turns_per_sec"),
        ),
        ("스텝당 기울기 변화 [°]", "{:.2f}°", tilt_change),
    )
    fig, axes = plt.subplots(1, 3, figsize=(10, 5.2))
    fig.subplots_adjust(0.05, 0.17, 0.985, 0.72, wspace=0.28)
    for ax, (title, fmt, read) in zip(axes, panels, strict=True):
        series = {kind: read(kind) for kind in BEST}
        bars(ax, ["실제 미로"], series, fmt, 0.3)
        ax.set_ylim(0, 1.18 * max(groups[0].max() for groups in series.values()))
        ax.set_title(title, loc="left", fontsize=11)
    add_legend(fig, BEST)
    finish(
        fig,
        "E-03_penalty_effect.png",
        "감점 0.1을 넣으면 판을 더 부드럽게 움직인다",
        "실제 미로(3단계), best 정책, 시드 6개. 모두 낮을수록 부드럽다",
        "첫째·셋째는 랜덤화 켬, 둘째는 노이즈·지연 없이 정책만 본 값이다. 시뮬레이션 결과.",
    )


def plot_action_scale(best, extra) -> None:
    def rates(kind, stage):
        runs = (best[kind][stage], extra[kind]["action_scale_045"][str(stage)])
        return [
            np.array([run["success_rate"] for run in group]) * 100 for group in runs
        ]

    mappo = {
        3: [MAPPO_REAL_MAZE, MAPPO_REAL_MAZE],
        4: [mappo_random_maze(), MAPPO_RANDOM_MAZE_045],
    }
    titles = {3: "3단계 · 실물과 같은 미로 [%]", 4: "4단계 · 무작위 미로 [%]"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.4))
    fig.subplots_adjust(0.075, 0.18, 0.985, 0.72, wspace=0.16)
    for ax, (stage, title) in zip(axes, titles.items(), strict=True):
        series = {kind: rates(kind, stage) for kind in BEST} | {"mappo": mappo[stage]}
        bars(
            ax, ["행동 크기 1.0", "행동 크기 0.45\n(실물 조건)"], series, "{:.1f}", 0.24
        )
        ax.set(ylim=(0, 116), yticks=range(0, 101, 20))
        ax.set_title(title, loc="left", fontsize=11.5)
    add_legend(fig, COLORS)
    finish(
        fig,
        "E-03_action_scale.png",
        "0.45로 줄여도 실제 미로는 모두 푼다. 무작위 미로는 성공률이 떨어진다",
        "시드마다 100회 평가의 평균 성공률. 랜덤화 켬, best 정책",
        "점이 없는 MAPPO 막대는 B가 알려 준 시드 평균이다. 시뮬레이션 결과.",
    )


def main() -> None:
    setup()
    best = {kind: summaries(path) for kind, path in BEST.items()}
    extra = json.loads(EXTRA.read_text(encoding="utf-8"))
    plot_effect(best, extra)
    plot_action_scale(best, extra)


if __name__ == "__main__":
    main()
