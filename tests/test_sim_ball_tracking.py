"""공 추적 전체 연결 시험 (시뮬레이션).

scripts/sim_ball_frames.py가 실제 미로를 실물 카메라 자리에서 렌더링하고, C++ ball_replay가 run_real과 같은 경로
(ArUco 판 자세 → 투영 → BallTracker)로 처리한 결과를 정답과 비교한다. ball_replay가 빌드되어 있어야 한다
(build/core/apps/ball_replay, 다른 폴더면 TWINTILT_BUILD_DIR). 없으면 건너뛴다.
"""

from __future__ import annotations

import csv
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import sim_ball_frames

REPLAY = (
    Path(os.environ.get("TWINTILT_BUILD_DIR", ROOT / "build"))
    / "core"
    / "apps"
    / "ball_replay"
)

pytestmark = pytest.mark.skipif(
    not REPLAY.exists(), reason=f"ball_replay가 없습니다: {REPLAY}"
)


def replay(name: str, tmp_path: Path) -> list[dict]:
    frames = tmp_path / name
    sim_ball_frames.run(name, frames)
    out = tmp_path / f"{name}.csv"
    subprocess.run(
        [str(REPLAY), "--frames", str(frames), "--out", str(out)],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    with open(out) as f:
        return list(csv.DictReader(f))


def errors_mm(rows: list[dict], x: str, y: str) -> list[float]:
    return [
        1000
        * math.hypot(
            float(r[x]) - float(r["truth_x"]), float(r[y]) - float(r["truth_y"])
        )
        for r in rows
        if r["visible"] == "1" and r[x]
    ]


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[int(q * (len(values) - 1))]


# 구르는 공(벽 충돌 포함)과 칸막이에 붙어 구르는 공: 매 프레임 찾고, 판 밖 주황 손잡이를 잡지 않는다
@pytest.mark.parametrize("name", ["roll", "wall"])
def test_tracks_rolling_ball(name, tmp_path):
    rows = replay(name, tmp_path)
    assert all(r["pose"] == "1" for r in rows), "판 자세를 못 구한 프레임이 있다"
    assert all(r["status"] == "updated" for r in rows), {r["status"] for r in rows}
    meas = errors_mm(rows, "meas_x", "meas_y")
    est = errors_mm(rows, "est_x", "est_y")
    assert len(meas) == len(rows)
    assert percentile(meas, 0.95) < 3.0
    assert max(meas) < 4.0
    assert max(est) < 5.0


# 출구로 빠져 사라진 공: 0.5초 동안 예측으로 버티고 놓친다.
# 출구 성공 판정은 마지막 측정 위치로 한다. 예측은 벽을 모르고 마지막 속도로 나아가 판 밖까지 간다 (12.20 시뮬레이션)
def test_ball_disappears_into_exit(tmp_path):
    maze = sim_ball_frames.load_maze(sim_ball_frames.MAZE_YAML)
    rows = replay("exit", tmp_path)
    hidden = [r for r in rows if r["visible"] == "0"]
    assert hidden, "공이 출구에 닿지 않았다"
    assert all(r["status"] == "not_found" for r in hidden)
    t0 = float(hidden[0]["t"])
    lost = [r for r in hidden if not r["est_x"]]
    assert lost, "공을 놓치지 않았다"
    assert 0.45 <= float(lost[0]["t"]) - t0 <= 0.55
    last_seen = [r for r in rows if r["meas_x"]][-1]
    gap = math.hypot(
        float(last_seen["meas_x"]) - maze.exit_m[0],
        float(last_seen["meas_y"]) - maze.exit_m[1],
    )
    assert gap < maze.exit_radius_m + maze.ball_radius_m, gap
