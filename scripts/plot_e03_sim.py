#!/usr/bin/env python3
"""E-03 시뮬레이션 그림: v2 PPO와 v3 PPO의 학습 곡선, 단계별 성공률, 도달 시간과 판 움직임.

평가 결과는 docs/ 아래 json을, 학습 곡선은 runs/의 TensorBoard 기록을 읽는다.

예: python scripts/plot_e03_sim.py [--runs runs]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from twintilt.rl.history import load_scalars
from twintilt.rl.logger import Tags
from twintilt.sim.maze_model import REPO_ROOT

FIGURES = REPO_ROOT / "analysis" / "figures"
DATA = REPO_ROOT / "docs" / "experiments" / "data"
BEST = {
    "v2": REPO_ROOT / "docs" / "tests" / "data" / "gate2_ppo.json",
    "v3": DATA / "E-03_ppo_v3_best_dr.json",
}
NEW_MAZES = DATA / "E-03_ppo_new_mazes.json"
NEW = 5  # 4단계의 새 미로를 표에서 다섯 번째 칸으로 다룬다
COLORS = {"v2": "#f47230", "v3": "#257de0"}
NAMES = {"v2": "v2 PPO (시드 3개)", "v3": "v3 PPO (시드 6개)"}
INK, SUB, GRID = "#191919", "#666666", "#e4e4e4"


def setup() -> None:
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
            "ytick.left": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "axes.axisbelow": True,
        }
    )


def finish(fig, name: str, title: str, subtitle: str, note: str) -> None:
    fig.text(0.02, 0.965, title, fontsize=15, weight="bold", va="top")
    fig.text(0.02, 0.895, subtitle, fontsize=10.5, color=SUB, va="top")
    fig.text(0.02, 0.02, note, fontsize=9, color=SUB, va="bottom")
    fig.savefig(FIGURES / name, dpi=130, facecolor="white")
    plt.close(fig)
    print(f"저장: {FIGURES / name}")


def summaries(path: Path) -> dict[int, list[dict]]:
    """평가 json에서 단계 → 시드별 요약."""
    out: dict[int, list[dict]] = {}

    def walk(node) -> None:
        if isinstance(node, dict):
            if "summary" in node and "stage" in node:
                out.setdefault(node["stage"], []).append(node["summary"])
                return
            node = list(node.values())
        if isinstance(node, list):
            for child in node:
                walk(child)

    walk(json.loads(path.read_text(encoding="utf-8"))["runs"])
    return out


def plot_learning(runs: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.subplots_adjust(0.075, 0.2, 0.9, 0.8)
    for version, color in COLORS.items():
        folders = sorted((runs / "ppo").glob(f"env-{version}/ppo-curriculum-dr_s*"))
        curves = [
            load_scalars(folder).get(Tags.EVAL_SUCCESS_RATE) for folder in folders
        ]
        steps = curves[0][:, 0] / 1e4
        rates = np.array([curve[:, 1] for curve in curves]) * 100
        ax.plot(steps, rates.T, color=color, lw=0.9, alpha=0.28)
        mean = rates.mean(axis=0)
        ax.plot(steps, mean, color=color, lw=2.4)
        ax.annotate(
            f"{version} {mean[-1]:.0f}%",
            (steps[-1], mean[-1]),
            xytext=(10, 5 if version == "v3" else -9),
            textcoords="offset points",
            va="center",
            weight="bold",
            annotation_clip=False,
        )
        print(f"{version} 평균 90% 첫 도달: {steps[np.argmax(mean >= 90)]:.0f}만 스텝")
    ax.set(xlim=(0, 300), ylim=(0, 102), xlabel="학습 스텝 [만]")
    ax.set_ylabel("4단계 성공률 [%]")
    lines = [Line2D([], [], color=c, lw=2.4, label=NAMES[v]) for v, c in COLORS.items()]
    lines.append(Line2D([], [], color=SUB, lw=0.9, label="시드 하나 (굵은 선은 평균)"))
    ax.legend(handles=lines, loc="lower right", frameon=False)
    finish(
        fig,
        "E-03_learning_curve.png",
        "무작위 미로(4단계) 성공률 90%까지 v3는 90만, v2는 270만 스텝",
        "시드 평균 기준. 학습 중 10만 스텝마다 한 결정적 평가, 랜덤화 켬",
        "평가 조건이 다르다: v2는 20회, v3는 50회이고 미로 번호도 다르다. 추세만 본다.",
    )


def bars(ax, results, stages, labels, key, scale, fmt, dots, width) -> None:
    for i, stage in enumerate(stages):
        for j, (version, color) in enumerate(COLORS.items()):
            values = np.array([run[key] for run in results[version][stage]]) * scale
            x = i + (j - 0.5) * (width + 0.03)
            ax.bar(x, values.mean(), width, color=color)
            # 점이 막대 바로 위에 있으면 숫자를 점 위로 올린다
            near = dots and values.max() - values.mean() < 10
            top = values.max() if near else values.mean()
            if dots:
                offsets = np.linspace(-0.3, 0.3, len(values)) * width
                style = {"s": 26, "color": "white", "edgecolor": INK, "zorder": 3}
                ax.scatter(x + offsets, values, clip_on=False, **style)
            ax.annotate(
                fmt.format(values.mean()),
                (x, top),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                weight="bold",
                fontsize=10,
            )
    ax.set_xticks(range(len(stages)), labels)
    ax.tick_params(axis="x", length=0, labelcolor=INK)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=REPO_ROOT / "runs")
    args = parser.parse_args()
    setup()
    plot_learning(args.runs)

    results = {version: summaries(path) for version, path in BEST.items()}
    new = json.loads(NEW_MAZES.read_text(encoding="utf-8"))
    for version in COLORS:
        results[version][NEW] = list(new[version].values())
    legend = [Patch(color=c, label=NAMES[v]) for v, c in COLORS.items()]
    at = {"loc": "upper left", "bbox_to_anchor": (0.012, 0.86), "frameon": False}

    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.subplots_adjust(0.075, 0.2, 0.98, 0.73)
    names = ["벽 없는 판", "L자", "실제 미로", "무작위 미로", "새 무작위 미로"]
    labels = [f"{min(i, 4)}단계\n{name}" for i, name in enumerate(names, 1)]
    stages = [1, 2, 3, 4, NEW]
    bars(ax, results, stages, labels, "success_rate", 100, "{:.1f}", True, 0.26)
    ax.set(ylim=(0, 100), ylabel="성공률 [%]")
    dot = Line2D([], [], ls="", marker="o", mfc="white", mec=INK, label="시드 하나")
    fig.legend(handles=[*legend, dot], ncol=3, **at)
    finish(
        fig,
        "E-03_success_by_stage.png",
        "v3는 모든 단계에서 성공률이 v2와 같거나 높다",
        "막대와 숫자는 시드 평균 [%]. 시드마다 100회, 랜덤화 켬, best 정책",
        "환경, ent_coef, best 선택 규칙, 시드 수가 함께 바뀌어 원인을 하나로 말할 수 없다.",
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
    fig.subplots_adjust(0.075, 0.17, 0.98, 0.72, wspace=0.22)
    panels = (
        ("mean_time_sec", "출구 도달 시간 [초]", "{:.1f}초", 17),
        ("tilt_change_mean_deg", "스텝당 기울기 변화 [°]", "{:.2f}°", 1),
    )
    for ax, (key, title, fmt, top) in zip(axes, panels, strict=True):
        bars(ax, results, [3, 4], labels[2:4], key, 1, fmt, False, 0.2)
        ax.set(ylim=(0, top), xlim=(-0.6, 1.6))
        ax.set_title(title, loc="left", fontsize=11.5)
    fig.legend(handles=legend, ncol=2, **at)
    finish(
        fig,
        "E-03_time_and_motion.png",
        "v3는 4단계에서 더 빠르지만, 판을 더 많이 움직인다",
        "시드 평균, 랜덤화 켬, best 정책. 두 지표 모두 낮을수록 좋다",
        "도달 시간은 성공한 회차의 평균이다. 시뮬레이션 결과.",
    )


if __name__ == "__main__":
    main()
