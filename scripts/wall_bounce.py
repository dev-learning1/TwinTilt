#!/usr/bin/env python3
"""벽 반발 계수를 실물 기록과 시뮬레이션에서 같은 방법으로 잰다 (docs/obs_spec.md 9절 3번).

입구 통로(오른쪽 위, y 방향으로 곧은 통로)에서 판을 roll로 기울여 공을 위 외벽과 아래 내벽("4 가로 오른쪽")에 부딪치게 한다.
기울인 채 기다리면 공이 여러 번 튕기며 느려져서, 한 번 기울일 때 여러 속도의 반발을 얻는다.

    # 실물: tilt_speed go --ball로 남긴 CSV (공 측정 위치 ball_meas_y, 카메라 60 fps)
    python scripts/wall_bounce.py real captures/12.22/wall_bounce/roll3.csv [더 많은 CSV ...]
    # 시뮬레이션: 같은 통로·같은 기울기 순서로 돌려 60 fps로 뽑아 같은 분석을 한다
    python scripts/wall_bounce.py sim --amps 3 5 7 [--reps 3] [--stiffness 3e5 --damping 250] [--noise-mm 1]

실물 기록 (판을 들고 공을 입구 통로 가운데에 놓은 뒤, 진폭마다 한 파일):
    tilt_speed go --profile roll:3:10,roll:3:10,roll:3:10,roll:3:10,roll:3:10 --hold-sec 3 --max-tilt-deg 8 \\
        --level-pitch-deg 1.0 --level-roll-deg 1.3 --imu /dev/ttyACM0 --ball --video roll3.avi --out roll3.csv

충돌마다 들어온 속도(충돌 앞 프레임의 2차식)와 되튄 거리(충돌 표본에서 되튀어 멈춘 꼭짓점까지)를 구한다.
되튄 거리가 주 지표다: 굴러오던 공은 충돌 뒤 바닥 마찰로 되튄 속도를 수십 ms 안에 잃어 60 fps로는 충돌 순간
반발 계수 e를 정확히 못 잰다 (e는 참고값). 들어온 속도가 --min-speed보다 느린 충돌(벽에 기대어 멈추는 중)은 뺀다.
y가 +로 움직이다 튕기면 위 외벽(outer), -로 움직이다 튕기면 아래 내벽(inner)이다.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FPS = 60.0
FIT_FRAMES = 6  # 충돌 앞뒤 각각 2차식에 쓰는 최대 프레임 수 (60 fps에서 0.1 s)
MIN_FIT_FRAMES = 4
MIN_SPEED_MPS = 0.08  # 벽에 기댄 공의 카메라 노이즈(약 1 mm)가 4~6 프레임 2차식에서 0.05 m/s 안팎으로 보인다
SPEED_BINS_MPS = (0.08, 0.15, 0.25, 0.35, 0.50)
REBOUND_WINDOW_SEC = (
    0.5  # 기울인 채 3초 머무는 동안 되튐은 이 안에 끝난다 (시뮬레이션 약 0.2 s)
)
START_M = (0.1208, 0.110)  # configs/mazes/real.yaml start_m (입구 통로 가운데)


@dataclass
class Bounce:
    source: str
    t: float  # 충돌 시각 [s] (충돌에 가장 가까운 표본)
    wall: str  # outer (위 외벽) / inner (아래 내벽)
    v_in: float  # 들어온 속도 크기 [m/s] (충돌 앞 프레임 2차식, 충돌 표본 시각)
    rebound_mm: float  # 되튄 거리: 충돌 표본에서 되튀어 가장 멀어진 곳까지 [mm]
    e: float  # 충돌 직후 2차식으로 구한 반발 계수 (참고값, 뒤 표본이 3개 미만이면 NaN)


def _fit(t: np.ndarray, y: np.ndarray) -> np.ndarray:
    """2차식 계수 (높은 차수부터). 점이 3개면 정확히 지난다."""
    return np.polyfit(t, y, 2)


def find_bounces(
    t: np.ndarray,
    y: np.ndarray,
    source: str = "",
    min_speed: float = MIN_SPEED_MPS,
    fit_frames: int = FIT_FRAMES,
) -> list[Bounce]:
    """시간순 공 y 위치에서 벽 충돌을 찾는다.

    t, y는 같은 길이의 1차원 배열 (NaN 없음, t 증가). 충돌 후보는 y가 방향을 바꾸는 표본(꼭짓점)이다.
    자유롭게 굴러가다 멈춰 돌아오는 꼭짓점과 벽에 기대어 떨리는 꼭짓점은 들어온 속도가 작아 min_speed로 걸러진다.

    주 지표는 되튄 거리다. 굴러오던 공은 충돌 뒤에도 앞으로 돌고 있어 바닥 마찰이 되튄 속도를 수십 ms 안에 없앤다
    (시뮬레이션 roll 5°에서 0.3 m/s로 부딪쳐 약 4 mm 되튐). 그래서 60 fps로는 충돌 순간 속도를 정확히 못 재고,
    e는 참고값으로만 남긴다. 실물과 시뮬레이션을 같은 60 fps 표본·같은 방법으로 비교한다.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    dy = np.diff(y)
    turns = [k for k in range(1, len(y) - 1) if dy[k - 1] * dy[k] < 0]
    out: list[Bounce] = []
    for i, k in enumerate(turns):
        prev_k = turns[i - 1] if i > 0 else -1
        next_k = turns[i + 1] if i + 1 < len(turns) else None
        # 충돌 표본 k는 접촉 중일 수 있어 2차식에 넣지 않는다. 앞 꼭짓점과 겹치지 않게 창을 줄인다
        n_before = min(fit_frames, k - prev_k - 1)
        if n_before < MIN_FIT_FRAMES:
            continue
        t0 = t[k]
        before = slice(k - n_before, k)
        p_in = _fit(t[before] - t0, y[before])
        v_in = float(np.polyval(np.polyder(p_in), 0.0))
        if abs(v_in) < min_speed or v_in * (y[k + 1] - y[k]) > 0:
            continue
        # 되튄 거리: 충돌 뒤 REBOUND_WINDOW_SEC 안(다음 꼭짓점까지)에서 충돌 표본으로부터 가장 멀어진 거리.
        # 창을 두는 까닭: 되튄 뒤 멈춘 공이 기울기가 바뀌어 같은 방향으로 굴러가면 다음 꼭짓점이 반대쪽 벽이 된다
        end = next_k if next_k is not None else len(y) - 1
        window = [j for j in range(k + 1, end + 1) if t[j] - t0 <= REBOUND_WINDOW_SEC]
        rebound = max(abs(y[j] - y[k]) for j in window) * 1000.0 if window else math.nan
        e = math.nan
        n_after = min(fit_frames, (next_k if next_k is not None else len(y)) - k - 1)
        if n_after >= 3:
            after = slice(k + 1, k + 1 + n_after)
            p_out = _fit(t[after] - t0, y[after])
            v_out = float(np.polyval(np.polyder(p_out), 0.0))
            if v_in * v_out < 0:
                e = abs(v_out) / abs(v_in)
        out.append(
            Bounce(
                source,
                float(t0),
                "outer" if v_in > 0 else "inner",
                abs(v_in),
                rebound,
                e,
            )
        )
    return out


def load_real_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """tilt_speed CSV에서 카메라 프레임마다 한 번씩 (프레임 시각, 측정 y [m])를 뽑는다.

    기록은 8 ms 주기라 같은 프레임이 여러 줄에 있다. 프레임 시각 = t - ball_age (t와 같은 시간축).
    공을 못 잰 프레임(ball_meas_y 빈칸)은 뺀다.
    """
    times: list[float] = []
    ys: list[float] = []
    seen: set[int] = set()
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            frame = int(float(row["ball_frame"]))
            meas = row.get("ball_meas_y", "")
            if frame <= 0 or frame in seen:
                continue
            seen.add(frame)
            try:
                y_mm = float(meas)
                t = float(row["t"]) - float(row["ball_age"])
            except ValueError:
                continue
            if math.isfinite(y_mm) and math.isfinite(t):
                times.append(t)
                ys.append(y_mm / 1000.0)
    order = np.argsort(times)
    return np.asarray(times)[order], np.asarray(ys)[order]


def roll_timeline(
    amps_deg: list[float], rate_deg: float, hold_sec: float
) -> list[tuple[float, float, float]]:
    """tilt_speed BuildTimeline과 같은 순서 (구간 길이 [s], 시작 [°], 끝 [°]): 0 → +A → 0 → -A → 0, 끝점마다 hold."""
    out = []
    for a in amps_deg:
        ramp = a / rate_deg
        out += [(hold_sec, 0, 0), (ramp, 0, a), (hold_sec, a, a), (ramp, a, 0)]
        out += [(ramp, 0, -a), (hold_sec, -a, -a), (ramp, -a, 0), (hold_sec, 0, 0)]
    return out


def simulate(
    amps_deg: list[float],
    rate_deg: float = 10.0,
    hold_sec: float = 3.0,
    stiffness: float | None = None,
    damping: float | None = None,
    timestep: float = 0.001,
    noise_mm: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """실제 미로에서 공을 출발점에 놓고 roll 목표를 timeline대로 움직여 60 fps 공 y [m]를 돌려준다.

    stiffness가 None이면 지금 모델의 벽(maze_board.xml)을 쓴다. 판은 위치 액추에이터가 목표를 따라간다 (env와 같은 모델).
    """
    import mujoco

    from twintilt.envs.core import ROLL_ACTUATOR
    from twintilt.sim.maze_model import (
        REPO_ROOT,
        ball_pos_board_m,
        build_model,
        load_maze,
        reset_ball,
    )

    model = build_model(load_maze(REPO_ROOT / "configs" / "mazes" / "real.yaml"))
    model.opt.timestep = timestep
    if stiffness is not None:
        for i in range(model.ngeom):
            if model.geom(i).name.split("/")[-1].startswith(("outer_", "wall_")):
                model.geom_solref[i] = (-stiffness, -(damping or 0.0))
                model.geom_priority[i] = 1
    data = mujoco.MjData(model)
    reset_ball(model, data, START_M)
    act = model.actuator(ROLL_ACTUATOR).id
    rng = np.random.default_rng(seed)
    sample_dt = 1.0 / FPS
    times, ys = [], []
    t, next_sample = 0.0, 0.0
    for dur, a0, a1 in roll_timeline(amps_deg, rate_deg, hold_sec):
        steps = max(1, round(dur / timestep))
        for s in range(steps):
            data.ctrl[act] = math.radians(a0 + (a1 - a0) * (s + 1) / steps)
            mujoco.mj_step(model, data)
            t += timestep
            if t >= next_sample:
                ys.append(
                    ball_pos_board_m(data)[1] + rng.normal(0.0, noise_mm / 1000.0)
                )
                times.append(t)
                next_sample += sample_dt
    return np.asarray(times), np.asarray(ys)


def summarize(bounces: list[Bounce]) -> str:
    """벽·들어온 속도 구간별 되튄 거리 [mm]와 참고 e (평균 ± 표준편차, 개수)."""

    def stat(values: list[float]) -> str:
        v = [x for x in values if math.isfinite(x)]
        if not v:
            return "     -      "
        sd = float(np.std(v, ddof=1)) if len(v) > 1 else math.nan
        return (
            f"{np.mean(v):5.1f} ± {sd:4.1f}"
            if max(v) > 2
            else f"{np.mean(v):5.2f} ± {sd:4.2f}"
        )

    lines = ["벽     | 들어온 속도 [m/s] | 되튄 거리 [mm] | 참고 e        | 개수"]
    for wall in ("outer", "inner"):
        for lo, hi in zip(SPEED_BINS_MPS, (*SPEED_BINS_MPS[1:], math.inf)):
            group = [b for b in bounces if b.wall == wall and lo <= b.v_in < hi]
            if not group:
                continue
            hi_text = f"{hi:.2f}" if math.isfinite(hi) else "   ~"
            lines.append(
                f"{wall:6s} | {lo:.2f} ~ {hi_text}       | {stat([b.rebound_mm for b in group])} | "
                f"{stat([b.e for b in group])} | {len(group)}"
            )
    return "\n".join(lines)


def write_bounces(path: Path, bounces: list[Bounce]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "t", "wall", "v_in_mps", "rebound_mm", "e"])
        for b in bounces:
            w.writerow(
                [
                    b.source,
                    f"{b.t:.4f}",
                    b.wall,
                    f"{b.v_in:.4f}",
                    f"{b.rebound_mm:.1f}",
                    f"{b.e:.3f}",
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--min-speed",
        type=float,
        default=MIN_SPEED_MPS,
        help="이보다 느리게 들어온 충돌은 뺀다 [m/s]",
    )
    parser.add_argument("--out", type=Path, help="충돌마다 한 줄 CSV로 저장")
    sub = parser.add_subparsers(dest="cmd", required=True)
    real = sub.add_parser("real", help="tilt_speed --ball CSV 분석")
    real.add_argument("csv", type=Path, nargs="+")
    sim = sub.add_parser("sim", help="같은 통로·기울기 순서로 시뮬레이션해 분석")
    sim.add_argument(
        "--amps", type=float, nargs="+", default=[3.0, 5.0, 7.0], help="roll 진폭 [°]"
    )
    sim.add_argument(
        "--reps",
        type=int,
        default=3,
        help="진폭마다 되풀이 횟수 (첫 회의 위 외벽 충돌은 출발점이 가까워 느리다)",
    )
    sim.add_argument("--rate", type=float, default=10.0, help="기울기 속도 [°/s]")
    sim.add_argument("--hold-sec", type=float, default=3.0)
    sim.add_argument(
        "--stiffness", type=float, help="벽 solref 강성 (주지 않으면 지금 모델)"
    )
    sim.add_argument("--damping", type=float, help="벽 solref 감쇠")
    sim.add_argument(
        "--noise-mm", type=float, default=0.0, help="카메라 측정 노이즈 표준편차 [mm]"
    )
    args = parser.parse_args()

    bounces: list[Bounce] = []
    if args.cmd == "real":
        for path in args.csv:
            t, y = load_real_csv(path)
            found = find_bounces(t, y, path.name, args.min_speed)
            print(f"{path}: 프레임 {len(t)}개, 충돌 {len(found)}개")
            bounces += found
    else:
        wall = (
            "지금 모델"
            if args.stiffness is None
            else f"solref -{args.stiffness:g} -{args.damping or 0:g}"
        )
        for amp in args.amps:
            t, y = simulate(
                [amp] * args.reps,
                args.rate,
                args.hold_sec,
                args.stiffness,
                args.damping,
                noise_mm=args.noise_mm,
            )
            found = find_bounces(t, y, f"sim roll {amp:g}", args.min_speed)
            print(f"시뮬레이션 roll ±{amp:g}° ({wall}): 충돌 {len(found)}개")
            bounces += found
    print(summarize(bounces))
    if args.out:
        write_bounces(args.out, bounces)
        print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
