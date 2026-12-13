#!/usr/bin/env python3
"""학습 곡선 그래프. 한 실험 ID의 시드들(runs/<algo>/env-v<N>/<exp_id>_s<seed>/)을 한 그림에 그린다.

PNG 4장: 학습 지표, 초반 학습 성공률, 손실, 보상 항목·움직임.
예: python scripts/plot_runs.py --exp-id ppo-stage3 --out build/plots
    python scripts/plot_runs.py --algo mappo --exp-id G1-mappo --out build/plots
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from twintilt.rl.history import Scalars, find_runs, load_scalars
from twintilt.rl.logger import Tags
from twintilt.sim.maze_model import REPO_ROOT

# 시드 순서대로 고정 (색 검증: 구분은 되나 밝은 배경 대비가 낮아 범례를 항상 붙인다)
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
TEXT, GRID = "#191919", "#e6e6e6"
STAGE_NAMES = {1: "빈 판", 2: "L자 벽", 3: "실제 미로", 4: "무작위 미로"}

# 한글 글꼴: 설치된 것 중 앞의 것 (없으면 기본 글꼴, 한글은 깨진다)
KOREAN_FONTS = ("NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "Malgun Gothic")
_installed = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in KOREAN_FONTS if f in _installed), "DejaVu Sans")

plt.rcParams.update(
    {
        "font.family": FONT,
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": "#666666",
        "xtick.color": "#666666",
        "ytick.color": "#666666",
        "axes.titlecolor": TEXT,
        "axes.titlesize": 11,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2,
        "axes.unicode_minus": False,
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", default=REPO_ROOT / "runs", type=Path)
    parser.add_argument("--algo", default="ppo", choices=("ppo", "mappo"))
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--env-version", type=int, help="없으면 가장 높은 버전")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--bin-steps", type=int, default=50_000, help="에피소드 값 구간 평균 폭"
    )
    parser.add_argument(
        "--early-steps", type=int, default=400_000, help="초반 확대 그래프 범위"
    )
    return parser.parse_args()


def binned(arr: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    if not len(arr):
        return arr[:, 0], arr[:, 0]
    idx = (arr[:, 0] // width).astype(int)
    bins = np.unique(idx)
    return (bins + 0.5) * width, np.array([arr[idx == b, 1].mean() for b in bins])


def mega(x, _=None) -> str:
    return f"{x / 1e6:g}M" if x else "0"


def plain(x, _=None) -> str:
    return f"{x:g}"


class Plotter:
    def __init__(self, runs: dict[int, Scalars], bin_steps: int) -> None:
        self.runs = runs
        self.bin_steps = bin_steps

    def color(self, seed: int) -> str:
        return COLORS[sorted(self.runs).index(seed) % len(COLORS)]

    def panel(
        self, ax, tag, title, ylabel, binned_data=False, scale=1.0, log=False, ylim=None
    ):
        for seed, scalars in sorted(self.runs.items()):
            arr = scalars.get(tag)
            if not len(arr):
                continue
            x, y = (
                binned(arr, self.bin_steps) if binned_data else (arr[:, 0], arr[:, 1])
            )
            ax.plot(x, y * scale, color=self.color(seed), label=f"시드 {seed}")
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("환경 스텝")
        ax.xaxis.set_major_formatter(mega)
        if log:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(plain)
            ax.yaxis.set_minor_formatter(lambda *_: "")
        if ylim:
            ax.set_ylim(*ylim)


def finish(fig, title: str, path: Path, top: float) -> None:
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(labels), frameon=False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(path)


def main() -> None:
    args = parse_args()
    found = [
        r
        for r in find_runs(args.runs)
        if r.algo == args.algo and r.exp_id == args.exp_id
    ]
    if not found:
        raise SystemExit(f"실행이 없습니다: {args.algo} {args.exp_id} ({args.runs})")
    version = args.env_version or max(r.env_version for r in found)
    found = [r for r in found if r.env_version == version]
    stage = found[0].stage
    name = f"{args.algo.upper()} {stage}단계({STAGE_NAMES.get(stage, '?')})"
    plot = Plotter({r.seed: load_scalars(r.path) for r in found}, args.bin_steps)
    bin_label = f"{args.bin_steps / 1e4:g}만 스텝 구간 평균"
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.algo}_{args.exp_id}_env-v{version}"

    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    plot.panel(
        axs[0, 0],
        Tags.EVAL_SUCCESS_RATE,
        "평가 성공률",
        "성공률 [%]",
        scale=100,
        ylim=(0, 105),
    )
    plot.panel(
        axs[0, 1],
        Tags.EVAL_MEAN_TIME_SEC,
        "평가 평균 도달 시간 (성공한 에피소드)",
        "시간 [s]",
    )
    plot.panel(
        axs[1, 0],
        Tags.TRAIN_EPISODE_REWARD,
        f"에피소드 총보상 ({bin_label})",
        "보상",
        binned_data=True,
    )
    plot.panel(
        axs[1, 1],
        Tags.TRAIN_EPISODE_LENGTH,
        f"에피소드 길이 ({bin_label}, 로그 축)",
        "스텝 (×0.05 s)",
        binned_data=True,
        log=True,
    )
    finish(
        fig,
        f"{name} 학습 지표 · ENV_VERSION {version}",
        out / f"{prefix}_metrics.png",
        0.95,
    )

    fig, ax = plt.subplots(figsize=(8, 3.6))
    for seed, scalars in sorted(plot.runs.items()):
        arr = scalars.get(Tags.TRAIN_SUCCESS_RATE)
        arr = arr[arr[:, 0] <= args.early_steps] if len(arr) else arr
        if len(arr):
            ax.plot(
                arr[:, 0], arr[:, 1] * 100, color=plot.color(seed), label=f"시드 {seed}"
            )
    ax.set_title(
        f"학습 성공률 (최근 100 에피소드), 처음 {args.early_steps / 1e4:g}만 스텝",
        loc="left",
    )
    ax.set_ylabel("성공률 [%]")
    ax.set_xlabel("환경 스텝")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x / 1e3:g}k" if x else "0")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / f"{prefix}_early_success.png", dpi=110)
    plt.close(fig)
    print(out / f"{prefix}_early_success.png")

    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    plot.panel(axs[0], Tags.LOSS_POLICY, "정책 손실", "손실", binned_data=True)
    plot.panel(
        axs[1],
        Tags.LOSS_VALUE,
        "가치 손실 (로그 축)",
        "손실",
        binned_data=True,
        log=True,
    )
    plot.panel(axs[2], Tags.LOSS_ENTROPY, "정책 엔트로피", "엔트로피", binned_data=True)
    finish(fig, f"{name} 손실 ({bin_label})", out / f"{prefix}_losses.png", 0.9)

    terms = [
        (Tags.reward("progress"), "진행 보상", "에피소드 합"),
        (Tags.reward("success"), "성공 보상", "에피소드 합"),
        (Tags.reward("smooth"), "부드러움 감점", "에피소드 합"),
        (Tags.reward("time"), "시간 감점", "에피소드 합"),
        (Tags.reward("timeout"), "시간 초과 감점", "에피소드 합"),
        (Tags.ENV_TILT_CHANGE_MEAN_DEG, "스텝당 기울기 변화", "°"),
    ]
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.5))
    for ax, (tag, title, ylabel) in zip(axs.flat, terms):
        plot.panel(ax, tag, title, ylabel, binned_data=True)
    finish(
        fig,
        f"{name} 보상 항목과 움직임 ({bin_label})",
        out / f"{prefix}_reward_terms.png",
        0.94,
    )


if __name__ == "__main__":
    main()
