#!/usr/bin/env python3
"""관문 2 그림: 도메인 랜덤화(DR)로 학습한 PPO와 끄고 학습한 PPO 비교.

- gate2_dr_trained.png: 학습 끔/켬 × 평가 끔/켬, 단계별 성공률·도달 시간 (점 = 시드).
  docs/tests/data/의 평가 기록 4개를 읽는다 (scripts/evaluate.py로 만든 것)
- gate2_learning.png: 학습 중 커리큘럼 레벨과 끝 레벨(4단계) 평가 성공률, 끔 vs 켬
- gate2_l_maze_trajectories.png: 2단계(L자)에서 공이 지나간 길. DR 학습 시드 2는 켠 평가에서
  1%만 성공한다. 자동 평가와 같은 조건(best, 결정적 행동, 같은 seed)으로 다시 돌린다

PPO 실행만 그린다.

예: python scripts/plot_gate2.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from stable_baselines3 import PPO

from twintilt.envs import ENV_VERSION
from twintilt.envs.core import InfoKeys
from twintilt.envs.env_single import MazeTiltSingleEnv
from twintilt.envs.reward import RewardConfig
from twintilt.rl.curriculum import CurriculumConfig, CurriculumEnv
from twintilt.rl.evaluation import EPISODES, SEED, checkpoint_path, stage_config
from twintilt.rl.history import Run, find_runs, load_scalars
from twintilt.rl.logger import Tags
from twintilt.sim.maze_model import REPO_ROOT

DATA = REPO_ROOT / "docs" / "tests" / "data"
# (라벨, 파일, 그룹, 색): 끔 학습은 파랑, 켬 학습은 주황, 끈 평가는 옅은 색
CONDITIONS = (
    ("학습 끔 · 평가 끔", "gate2_ppo_v2_off.json", "ppo/ppo-curriculum", "#b4cff2"),
    ("학습 끔 · 평가 켬", "gate2_ppo_v2_on.json", "ppo/ppo-curriculum", "#2a78d6"),
    ("학습 켬 · 평가 끔", "gate2_ppo_dr_off.json", "ppo/ppo-curriculum-dr", "#f7c9b6"),
    ("학습 켬 · 평가 켬", "gate2_ppo.json", "ppo/ppo-curriculum-dr", "#ec6a35"),
)
STAGE_LABELS = {
    1: "1 벽 없는 판",
    2: "2 L자",
    3: "3 실제 미로",
    4: "4 안 본\n무작위 미로",
}
SEED_COLORS = ("#257de0", "#f47230", "#00b894")
TEXT, MUTED, GRID, BOARD, WALL = "#191919", "#666666", "#e7e7e7", "#9c9c9c", "#444444"

KOREAN_FONTS = ("NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP", "Malgun Gothic")
_installed = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update(
    {
        "font.family": next(
            (f for f in KOREAN_FONTS if f in _installed), "DejaVu Sans"
        ),
        "font.size": 11,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 12,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
        "savefig.dpi": 160,
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "analysis" / "figures")
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def save(fig, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(path)


# ── 학습 × 평가 조건 막대 ──────────────────────────────────────


def plot_conditions(out: Path) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8))
    width = 0.2
    stages = sorted(STAGE_LABELS)
    for k, (label, file, group, color) in enumerate(CONDITIONS):
        result = json.loads((DATA / file).read_text(encoding="utf-8"))["groups"][group]
        for ax, metric, scale in (
            (axs[0], "success_rate", 100),
            (axs[1], "mean_time_sec", 1),
        ):
            x = np.arange(len(stages)) + (k - 1.5) * width
            means = [result[str(s)][metric]["mean"] * scale for s in stages]
            ax.bar(x, means, width, color=color, label=label, zorder=2)
            for xi, s in zip(x, stages):
                seeds = [v * scale for v in result[str(s)][metric]["seeds"]]
                ax.scatter(
                    [xi] * len(seeds),
                    seeds,
                    s=14,
                    color="white",
                    edgecolor=TEXT,
                    lw=0.7,
                    zorder=3,
                )
    for ax, title, ylabel in (
        (axs[0], "성공률", "성공률 [%] (시드 3개 × 100회)"),
        (axs[1], "도달 시간", "평균 도달 시간 [s]"),
    ):
        ax.set_xticks(np.arange(len(stages)), [STAGE_LABELS[s] for s in stages])
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylabel)
    axs[0].axhline(90, color=TEXT, lw=1, ls="--", zorder=1)
    axs[0].set_ylim(0, 108)
    handles, labels = axs[0].get_legend_handles_labels()
    handles.append(Line2D([], [], color=TEXT, lw=1, ls="--"))
    labels.append("관문 2 기준 90%")
    fig.legend(handles, labels, loc="upper right", ncol=5, frameon=False)
    fig.suptitle("랜덤화로 학습한 PPO (점 = 시드별)", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, out / "gate2_dr_trained.png")


# ── 학습 곡선 ─────────────────────────────────────────────────

LEVEL_LABELS = (
    "1 빈 판",
    "2 L자",
    "3 실제 30%",
    "3 실제 60%",
    "3 실제 미로",
    "4 무작위",
)


def plot_learning(runs: dict[str, list[Run]], out: Path) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.6))
    for exp, style in (("ppo-curriculum", ":"), ("ppo-curriculum-dr", "-")):
        for run in runs[exp]:
            scalars = load_scalars(run.path)
            color = SEED_COLORS[run.seed % len(SEED_COLORS)]
            level = scalars.get(Tags.CURRICULUM_LEVEL)
            axs[0].step(
                level[:, 0] / 1e6,
                level[:, 1] + 1,
                where="post",
                color=color,
                ls=style,
                lw=2,
            )
            ev = scalars.get(Tags.EVAL_SUCCESS_RATE)
            axs[1].plot(ev[:, 0] / 1e6, ev[:, 1] * 100, color=color, ls=style, lw=2)
    axs[0].set_yticks(range(1, len(LEVEL_LABELS) + 1), LEVEL_LABELS)
    axs[0].set_xlim(0, 1.3)
    axs[0].set_title("커리큘럼 레벨 (처음 130만 스텝)", loc="left")
    axs[0].set_xlabel("환경 스텝 [백만]")
    axs[0].annotate(
        "DR 시드 2: 1단계에서 74만 스텝 머묾\n(확률적 행동 성공률이 승급 기준 90% 아래)",
        (0.74, 1),
        xytext=(0.5, 2.25),
        fontsize=9,
        color=TEXT,
        arrowprops={"arrowstyle": "->", "color": MUTED},
    )
    axs[1].set_title("끝 레벨(4단계) 평가 성공률 (학습 중 20회)", loc="left")
    axs[1].set_xlabel("환경 스텝 [백만]")
    axs[1].set_ylabel("성공률 [%]")
    axs[1].set_ylim(0, 105)
    handles = [
        Line2D([], [], color=c, lw=2, label=f"시드 {i}")
        for i, c in enumerate(SEED_COLORS)
    ] + [
        Line2D([], [], color=MUTED, lw=2, ls=":", label="DR 끔 학습"),
        Line2D([], [], color=MUTED, lw=2, ls="-", label="DR 켬 학습"),
    ]
    fig.legend(handles=handles, loc="upper right", ncol=5, frameon=False)
    fig.suptitle("PPO 커리큘럼 학습: 랜덤화 끔 vs 켬", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, out / "gate2_learning.png")


# ── 2단계 궤적 ────────────────────────────────────────────────


def collect(run: Run, randomize, episodes: int, seed: int):
    """자동 평가(evaluate_single)와 같은 환경에서 판마다 {path [m], success}와 미로."""
    config = run.config
    env = CurriculumEnv(
        MazeTiltSingleEnv(
            None,
            dict(config["env"]),
            RewardConfig(**config["reward"]),
            randomize=None if randomize is None else dict(randomize),
        ),
        stage_config(2, CurriculumConfig.from_dict(config["curriculum"]).random_maze),
        eval=True,
    )
    model = PPO.load(checkpoint_path(run), device="cpu")
    result = []
    for i in range(episodes):
        obs, info = env.reset(seed=seed if i == 0 else None)
        path, done = [info[InfoKeys.BALL_POS_M][:2]], False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            path.append(info[InfoKeys.BALL_POS_M][:2])
            done = terminated or truncated
        result.append(
            {"path": np.array(path), "success": bool(info[InfoKeys.IS_SUCCESS])}
        )
    maze = env.unwrapped.core.maze
    env.close()
    return result, maze


def plot_l_maze(panels: list[tuple[str, Run, object]], args, out: Path) -> None:
    fig, axs = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.9))
    for ax, (title, run, randomize) in zip(axs, panels):
        episodes, maze = collect(run, randomize, args.episodes, args.seed)
        hx, hy = (v / 2 * 1000 for v in maze.board_size_m)
        ex, ey = (v * 1000 for v in maze.exit_m)
        ax.add_patch(
            Rectangle((-hx, -hy), 2 * hx, 2 * hy, fill=False, ec=BOARD, lw=1.5)
        )
        for x1, y1, x2, y2 in maze.walls_m:
            ax.plot(
                [x1 * 1000, x2 * 1000],
                [y1 * 1000, y2 * 1000],
                color=WALL,
                lw=3,
                zorder=4,
            )
        ax.add_patch(
            Circle((ex, ey), maze.exit_radius_m * 1000, color="#cfcfcf", zorder=1)
        )
        color = SEED_COLORS[run.seed % len(SEED_COLORS)]
        for e in episodes:
            p = e["path"] * 1000
            ax.plot(
                p[:, 0],
                p[:, 1],
                color=color if e["success"] else "#d1453b",
                lw=0.6,
                alpha=0.35,
                zorder=2,
            )
        starts = np.array([e["path"][0] for e in episodes]) * 1000
        ax.scatter(starts[:, 0], starts[:, 1], s=10, color=TEXT, zorder=5)
        wins = sum(e["success"] for e in episodes)
        ax.set_title(
            f"{title}\n{len(episodes)}회 중 {wins}회 성공", loc="left", fontsize=11
        )
        ax.set_aspect("equal")
        ax.set_xlim(-hx - 8, hx + 8)
        ax.set_ylim(-hy - 8, hy + 8)
        ax.set_xlabel("x [mm]")
        ax.annotate(
            "출구",
            (ex, ey),
            xytext=(0, 16),
            textcoords="offset points",
            ha="center",
            fontsize=10,
        )
    axs[0].set_ylabel("y [mm]")
    fig.suptitle(
        "2단계(L자)에서 공이 지나간 길 (위에서 본 판, 빨강: 실패한 판, 점: 출발 위치)",
        x=0.01,
        ha="left",
        color=MUTED,
        fontsize=11,
    )
    fig.tight_layout()
    save(fig, out / "gate2_l_maze_trajectories.png")


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plot_conditions(args.out)
    runs = {
        exp: [
            r
            for r in find_runs(args.root)
            if r.algo == "ppo" and r.exp_id == exp and r.env_version == ENV_VERSION
        ]
        for exp in ("ppo-curriculum", "ppo-curriculum-dr")
    }
    plot_learning(runs, args.out)
    dr = {r.seed: r for r in runs["ppo-curriculum-dr"]}
    plot_l_maze(
        [
            ("DR 학습 시드 2 · 평가 끔", dr[2], None),
            ("DR 학습 시드 2 · 평가 켬", dr[2], dr[2].config["randomize"]),
            ("DR 학습 시드 0 · 평가 켬 (비교)", dr[0], dr[0].config["randomize"]),
        ],
        args,
        args.out,
    )


if __name__ == "__main__":
    main()
