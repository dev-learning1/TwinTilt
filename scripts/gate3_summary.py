#!/usr/bin/env python3
"""관문 3 실물 200회 기록을 정책별 CSV와 그림으로 정리한다 (docs/tests/gate3.md).

    python scripts/gate3_summary.py [--records captures/run_real]

records 폴더에는 run_real이 남긴 실행 폴더(episodes.csv, epNNN_steps.csv)가 있어야 한다.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]

# 12.26 실행 폴더의 시각. 진행한 순서이며 묶음마다 PPO 10회, MAPPO 10회다.
RUNS = {
    "ppo": [
        ["151926", "152802"],
        ["154350"],
        ["165815"],
        ["172038"],
        ["174532"],
        ["180656"],
        ["183908"],
        ["190230"],
        ["193632"],
        ["195841"],
    ],
    "mappo": [
        ["153327"],
        ["164404"],
        ["170640"],
        ["173200"],
        ["175628"],
        ["181653"],
        ["185145"],
        ["191258", "193031"],
        ["194732"],
        ["200745"],
    ],
}
NAMES = {"ppo": "PPO 시드 1", "mappo": "MAPPO 시드 0"}
COLORS = {"ppo": "#eb6834", "mappo": "#2a78d6"}  # analysis.ipynb와 같다
STALL_WINDOW = 20  # 스텝 (1초)
STALL_MM = 3.0


def motion(path: Path) -> dict[str, float]:
    """50 ms 기록에서 판과 공의 움직임을 구한다."""
    with path.open() as f:
        rows = list(csv.DictReader(f))

    def col(name: str) -> np.ndarray:
        return np.array([float(r[name]) for r in rows])

    t, bx, by = col("t"), col("ball_x"), col("ball_y")
    targets = (col("target_pitch"), col("target_roll"))
    change = sum(np.abs(np.diff(a)).sum() for a in targets) / t[-1]
    reversals = 0
    for a in targets:
        d = np.diff(a)
        d = d[np.abs(d) > 0.02]
        reversals += int((np.sign(d[1:]) != np.sign(d[:-1])).sum())
    k = STALL_WINDOW
    stopped = np.hypot(bx[k:] - bx[:-k], by[k:] - by[:-k]) < STALL_MM
    return {
        "target_change_dps": change,
        "target_reversals_per_sec": reversals / t[-1] / 2,
        "ball_path_m": np.hypot(np.diff(bx), np.diff(by)).sum() / 1000,
        "mean_imu_tilt_deg": np.hypot(col("imu_pitch"), col("imu_roll")).mean(),
        "ball_stopped_sec": np.diff(t)[k - 1 :][stopped].sum(),
    }


def collect(records: Path, algo: str) -> list[dict]:
    out: list[dict] = []
    for batch, runs in enumerate(RUNS[algo], 1):
        in_batch = 0
        for stamp in runs:
            folder = records / f"20261226-{stamp}"
            with (folder / "episodes.csv").open() as f:
                for row in csv.DictReader(f):
                    in_batch += 1
                    m = motion(folder / f"ep{int(row['episode']):03d}_steps.csv")
                    out.append(
                        {
                            "trial": len(out) + 1,
                            "batch": batch,
                            "trial_in_batch": in_batch,
                            "run": folder.name,
                            **row,
                            **{key: f"{value:.3f}" for key, value in m.items()},
                        }
                    )
        assert in_batch == 10, f"{algo} 묶음 {batch}: {in_batch}회"
    return out


def plot(data: dict[str, list[dict]], out: Path) -> None:
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    names = ("NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP")
    plt.rcParams["font.family"] = next((n for n in names if n in fonts), "DejaVu Sans")
    plt.rcParams["axes.unicode_minus"] = False

    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    bins = np.arange(8.5, 16.01, 0.5)
    for offset, (algo, rows) in zip((-0.11, 0.11), data.items()):
        times = np.clip([float(r["duration_sec"]) for r in rows], 8.5, 15.99)
        count, _ = np.histogram(times, bins)
        center = (bins[:-1] + bins[1:]) / 2 + offset
        axs[0].bar(center, count, 0.2, color=COLORS[algo], label=NAMES[algo])
        for ax, key in ((axs[1], "target_change_dps"), (axs[2], "start_imu_roll_deg")):
            x = "batch" if ax is axs[1] else "trial_in_batch"
            y = [
                np.median([float(r[key]) for r in rows if r[x] == i])
                for i in range(1, 11)
            ]
            ax.plot(range(1, 11), y, marker="o", color=COLORS[algo])
    axs[0].set(title="도달 시간 분포", xlabel="초 (마지막 칸은 15.5초 이상)")
    axs[0].legend(frameon=False)
    axs[1].set(title="목표 기울기 변화량 (°/s, 중앙값)", xlabel="묶음")
    axs[1].set_ylim(0, 8)
    axs[2].set(title="시작 roll (°, 중앙값)", xlabel="다시 잡은 뒤 회차")
    for ax in axs:
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--records", type=Path, default=ROOT / "captures/run_real")
    args = parser.parse_args()
    data = {algo: collect(args.records, algo) for algo in RUNS}
    for algo, rows in data.items():
        path = ROOT / f"docs/tests/data/gate3_{algo}_episodes.csv"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        times = [float(r["duration_sec"]) for r in rows]
        print(
            f"{NAMES[algo]}: {sum(r['success'] == '1' for r in rows)}/{len(rows)}, "
            f"평균 {np.mean(times):.2f}초, 중앙값 {np.median(times):.2f}초, "
            f"멈춤 2초 초과 {sum(float(r['ball_stopped_sec']) > 2 for r in rows)}회, "
            f"늦은 주기 {sum(int(r['late']) for r in rows)}, "
            f"시간 {min(times):.2f}~{max(times):.2f}초"
        )
    plot(data, ROOT / "analysis/figures/gate3_real.png")


if __name__ == "__main__":
    main()
