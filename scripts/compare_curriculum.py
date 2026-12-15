#!/usr/bin/env python3
"""커리큘럼 PPO·MAPPO 비교 (실험 E-01): 관문 1 평가 수치와 그래프.

1. 이 PC의 MAPPO 실행(runs/)을 벽 없는 판(1단계)과 실제 미로(3단계)에서 100회씩 평가하고,
   레벨별 도달 스텝과 함께 json에 저장한다. runs/가 없으면 저장해 둔 json을 그대로 쓴다
2. 실행 히스토리 엑셀(두 사람의 기록)과 그 json으로 그래프(PNG)를 그린다

ENV_VERSION이 다르거나 도메인 랜덤화 켬/끔이 다른 결과는 섞지 않는다 (CONVENTIONS 7.4절). 기본은 지금 버전의
랜덤화를 끈 실행이다. --randomize를 주면 랜덤화로 학습한 실행(실험 ID 접미사 -dr)끼리 비교한다.
v1의 파일 이름은 E-01_*, 그 뒤 버전은 E-01_v<N>_*, 랜덤화를 켠 쪽은 뒤에 _dr이 붙는다.

예: python scripts/compare_curriculum.py
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from openpyxl import load_workbook

from twintilt.envs import ENV_VERSION
from twintilt.envs.core import InfoKeys
from twintilt.envs.env_multi import MazeTiltMultiEnv
from twintilt.rl.history import find_runs, load_scalars
from twintilt.rl.logger import Tags
from twintilt.rl.mappo.policy import MultiAgentPolicy
from twintilt.rl.mappo.trainer import BEST_CHECKPOINT, CHECKPOINT_DIR, load_checkpoint
from twintilt.sim.maze_gen import curriculum_maze
from twintilt.sim.maze_model import REPO_ROOT

PPO_ID, MAPPO_ID = "ppo-curriculum", "mappo-curriculum"
HISTORY = REPO_ROOT / "docs" / "experiments" / "run_history.xlsx"
DATA_DIR = REPO_ROOT / "docs" / "experiments" / "data"
FIGURES = REPO_ROOT / "analysis" / "figures"
EPISODES, SEED = 100, 20000  # 최종 평가와 같은 조건

# 방식마다 색 고정 (밝은 배경에서 색각 이상 구분 검증)
ALGOS = {"ppo": ("PPO", "#2a78d6"), "mappo": ("MAPPO", "#eb6834")}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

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
    parser.add_argument("--runs", default=REPO_ROOT / "runs", type=Path)
    parser.add_argument("--history", default=HISTORY, type=Path)
    parser.add_argument("--data", type=Path, help="평가 수치 json (없으면 버전별 기본)")
    parser.add_argument("--out", default=FIGURES, type=Path)
    parser.add_argument("--env-version", type=int, default=ENV_VERSION)
    parser.add_argument(
        "--randomize",
        action="store_true",
        help="도메인 랜덤화로 학습한 실행(실험 ID 접미사 -dr)끼리 비교한다. 없으면 끈 실행끼리",
    )
    return parser.parse_args()


# ── 수치 ──────────────────────────────────────────────────────


def evaluate_stage(run, stage: int) -> dict[str, float | None]:
    """best 체크포인트를 그 단계 미로에서 결정적으로 평가한다."""
    data = load_checkpoint(run.path / CHECKPOINT_DIR / BEST_CHECKPOINT)
    config = data["config"]
    policy = MultiAgentPolicy(
        config["share_actor"], config["hidden_sizes"], config["log_std_init"]
    )
    policy.load_state_dict(data["policy"])
    policy.eval()
    env = MazeTiltMultiEnv(curriculum_maze(stage), run.config["env"])
    times, speeds = [], []
    for episode in range(EPISODES):
        obs, _ = env.reset(seed=SEED if episode == 0 else None)
        steps = 0
        while env.agents:
            actions, _ = policy.act(obs, deterministic=True)
            obs, _, _, _, infos = env.step(actions)
            steps += 1
        if infos["arm_l"]["is_success"]:
            times.append(steps * env.core.control_period_sec)
            # 성공 판정에 쓴 속도 = 출구 원 진입 순간 속도 (obs_spec 6절)
            speeds.append(float(infos["arm_l"][InfoKeys.EXIT_ENTRY_SPEED_MPS]))
    env.close()
    return {
        "success_rate": len(times) / EPISODES,
        "mean_time_sec": float(np.mean(times)) if times else None,
        "median_success_speed_mps": float(np.median(speeds)) if speeds else None,
    }


# 랜덤화로 학습한 실행의 실험 ID 접미사 (CONVENTIONS 7.5절)
RANDOMIZE_SUFFIX = "-dr"


def exp_id(base: str, randomized: bool) -> str:
    return base + RANDOMIZE_SUFFIX if randomized else base


def file_prefix(env_version: int, randomized: bool = False) -> str:
    prefix = "E-01" if env_version == 1 else f"E-01_v{env_version}"
    return prefix + ("_dr" if randomized else "")


def default_data(env_version: int, randomized: bool = False) -> Path:
    suffix = "" if env_version == 1 else f"_env-v{env_version}"
    return DATA_DIR / f"E-01_mappo_gate{suffix}{'_dr' if randomized else ''}.json"


def collect(
    runs_root: Path, data_path: Path, env_version: int, randomized: bool = False
) -> dict:
    """MAPPO 실행의 1·3단계 평가와 레벨별 도달 스텝. runs/가 없으면 저장한 json."""
    # 평가는 지금 환경에서만 할 수 있다. 다른 버전은 저장한 json을 쓴다
    runs = [
        r
        for r in find_runs(runs_root)
        if r.exp_id == exp_id(MAPPO_ID, randomized)
        and r.condition == (env_version, randomized)
        and env_version == ENV_VERSION
    ]
    if not runs:
        return json.loads(data_path.read_text(encoding="utf-8"))
    result = {"episodes": EPISODES, "seed": SEED, "seeds": {}}
    for run in runs:
        level = load_scalars(run.path).get(Tags.CURRICULUM_LEVEL)
        levels = len(run.config["curriculum"]["levels"])
        reach = {
            str(k): int(level[level[:, 1] >= k, 0][0])
            for k in range(1, levels)
            if (level[:, 1] >= k).any()
        }
        result["seeds"][str(run.seed)] = {
            "level_reach_step": reach,
            "stage1": evaluate_stage(run, 1),
            "stage3": evaluate_stage(run, 3),
        }
    data_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def read_history(
    path: Path, env_version: int, randomized: bool = False
) -> tuple[dict, dict]:
    """(algo → 시드별 행, algo → 시드별 평가 곡선 (N, 3) [step, 성공률, 도달 시간])."""
    book = load_workbook(path, read_only=True)
    values = book["실행 기록"].iter_rows(values_only=True)
    header = next(values)
    rows = {algo: {} for algo in ALGOS}
    ids = {}
    for values_row in values:
        row = dict(zip(header, values_row))
        algo = row.get("알고리즘")
        base = {"ppo": PPO_ID, "mappo": MAPPO_ID}.get(algo)
        # 랜덤화 열이 없는 옛 기록은 끈 실행이다
        label = row.get("랜덤화") or "끔"
        if (
            base
            and row["실험 ID"] == exp_id(base, randomized)
            and row["ENV_VERSION"] == env_version
            and label == ("켬" if randomized else "끔")
        ):
            rows[algo][int(row["시드"])] = row
            ids[row["실행 ID"]] = (algo, int(row["시드"]))
    points: dict = {key: [] for key in ids.values()}
    for run_id, step, success, time in book["평가 곡선"].iter_rows(
        min_row=2, values_only=True
    ):
        if run_id in ids:
            points[ids[run_id]].append(
                (step, success, np.nan if time is None else time)
            )
    curves = {algo: {} for algo in ALGOS}
    for (algo, seed), data in points.items():
        curves[algo][seed] = np.array(data, dtype=float)
    return rows, curves


def stage4_reach(rows: dict, gate: dict) -> dict[str, dict[int, int]]:
    """4단계에 도달한 스텝. PPO는 A의 메모("4단계 도달 248k"), MAPPO는 TensorBoard 기록."""
    ppo = {}
    for seed, row in rows["ppo"].items():
        found = re.search(r"4단계 도달 (\d+)k", row.get("메모") or "")
        if found:
            ppo[seed] = int(found.group(1)) * 1000
    mappo = {}
    for seed, data in gate["seeds"].items():
        reach = data["level_reach_step"]
        if reach:
            last = max(reach, key=int)
            if last == "5":
                mappo[int(seed)] = reach[last]
    return {"ppo": ppo, "mappo": mappo}


# ── 그래프 ────────────────────────────────────────────────────


def mega(x, _=None) -> str:
    return f"{x / 1e6:g}M" if x else "0"


def save(fig, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(path)


def plot_learning(curves: dict, out: Path, prefix: str) -> None:
    """마지막 레벨(안 본 무작위 미로) 평가 성공률. 가는 선은 시드, 굵은 선은 평균."""
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    last = max(s[-1, 0] for d in curves.values() for s in d.values())
    for ax, limit, title in zip(
        axs,
        (None, 1_200_000),
        (f"전체 ({last / 1e4:,.0f}만 스텝)", "처음 120만 스텝"),
    ):
        for algo, (name, color) in ALGOS.items():
            seeds = list(curves[algo].values())
            if not seeds:
                continue
            steps = seeds[0][:, 0]
            n = min(len(s) for s in seeds)
            for s in seeds:
                ax.plot(s[:, 0], s[:, 1] * 100, color=color, lw=0.8, alpha=0.35)
            mean = np.mean([s[:n, 1] for s in seeds], axis=0)
            ax.plot(steps[:n], mean * 100, color=color, lw=2.2, label=name)
        ax.set_title(title, loc="left")
        ax.set_xlabel("환경 스텝")
        ax.xaxis.set_major_formatter(mega)
        ax.set_ylim(0, 104)
        if limit:
            ax.set_xlim(0, limit)
    axs[0].set_ylabel("평가 성공률 [%] (안 본 무작위 미로)")
    axs[1].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, out / f"{prefix}_learning_curve.png")


def dot_panel(ax, values: dict, title: str, fmt: str, top: float | None = None) -> None:
    """방식별 시드 점과 평균선. values: algo → {seed: 값}."""
    for x, (algo, (_, color)) in enumerate(ALGOS.items()):
        data = values.get(algo, {})
        if not data:
            continue
        points = [data[s] for s in sorted(data)]
        offsets = np.linspace(-0.16, 0.16, len(points))
        ax.scatter(x + offsets, points, s=55, color=color, zorder=3)
        mean = float(np.mean(points))
        ax.hlines(mean, x - 0.28, x + 0.28, color=color, lw=2, zorder=2)
        ax.annotate(
            f"평균 {fmt.format(mean)}",
            (x, max(points)),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            color=TEXT,
            fontsize=10,
        )
    ax.set_xticks(range(len(ALGOS)), [name for name, _ in ALGOS.values()])
    ax.set_xlim(-0.6, len(ALGOS) - 0.4)
    everything = [v for d in values.values() for v in d.values()]
    ax.set_ylim(0, top or max(everything) * 1.22)
    ax.set_title(title, loc="left")
    ax.grid(axis="x", visible=False)


def plot_final(rows: dict, reach: dict, out: Path, prefix: str) -> None:
    def column(header: str, scale: float = 1.0) -> dict:
        return {
            algo: {
                seed: row[header] * scale
                for seed, row in rows[algo].items()
                if row.get(header) is not None
            }
            for algo in ALGOS
        }

    fig, axs = plt.subplots(2, 2, figsize=(9, 7))
    dot_panel(
        axs[0, 0], column("최종 성공률", 100), "최종 성공률 [%]", "{:.1f}", top=112
    )
    dot_panel(axs[0, 1], column("최종 도달 시간 [s]"), "도달 시간 [s]", "{:.2f}")
    dot_panel(
        axs[1, 0],
        column("최종 기울기 변화 [°/step]"),
        "스텝당 기울기 변화 [°]",
        "{:.2f}",
    )
    dot_panel(
        axs[1, 1],
        {a: {s: v / 1000 for s, v in d.items()} for a, d in reach.items()},
        "4단계 도달 [천 스텝]",
        "{:.0f}",
    )
    if not reach["ppo"]:
        axs[1, 1].annotate(
            "PPO 기록 없음",
            (0, 0.5),
            xycoords=("data", "axes fraction"),
            ha="center",
            color=MUTED,
        )
    fig.suptitle(
        "시드 0~2, 안 본 무작위 미로 100회 (점: 시드, 선: 평균)",
        x=0.01,
        ha="left",
        color=MUTED,
        fontsize=11,
    )
    fig.tight_layout()
    save(fig, out / f"{prefix}_final_compare.png")


def plot_levels(gate: dict, out: Path, prefix: str) -> None:
    """MAPPO가 레벨을 올라간 시점 (시드별 점)."""
    names = ["2단계", "3단계 f=0.3", "3단계 f=0.6", "3단계", "4단계"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    markers = ("o", "s", "^")
    for (seed, data), marker in zip(sorted(gate["seeds"].items()), markers):
        reach = data["level_reach_step"]
        keys = sorted(reach, key=int)
        ax.plot(
            [reach[k] / 1000 for k in keys],
            [int(k) - 1 for k in keys],
            marker=marker,
            color=ALGOS["mappo"][1],
            lw=1.2,
            ms=7,
            alpha=0.85,
            label=f"시드 {seed}",
        )
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("환경 스텝 [천]")
    ax.set_xlim(left=0)
    ax.set_title("MAPPO 커리큘럼 승급 시점", loc="left")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, out / f"{prefix}_mappo_levels.png")


def main() -> None:
    args = parse_args()
    prefix = file_prefix(args.env_version, args.randomize)
    data = args.data or default_data(args.env_version, args.randomize)
    gate = collect(args.runs, data, args.env_version, args.randomize)
    rows, curves = read_history(args.history, args.env_version, args.randomize)
    args.out.mkdir(parents=True, exist_ok=True)
    plot_learning(curves, args.out, prefix)
    plot_final(rows, stage4_reach(rows, gate), args.out, prefix)
    plot_levels(gate, args.out, prefix)


if __name__ == "__main__":
    main()
