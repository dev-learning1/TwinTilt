"""scripts/wall_bounce.py의 충돌 찾기와 실물 CSV 읽기."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "wall_bounce.py"
spec = importlib.util.spec_from_file_location("wall_bounce", SCRIPT)
wall_bounce = importlib.util.module_from_spec(spec)
sys.modules["wall_bounce"] = wall_bounce  # dataclass가 모듈을 찾는다
spec.loader.exec_module(wall_bounce)

FPS = 60.0


def bounce_track(
    v_in: float, v_out: float, decel: float, t_hit: float = 0.5, duration: float = 1.2
) -> tuple[np.ndarray, np.ndarray]:
    """y=0 벽으로 v_in [m/s]로 다가와 v_out으로 되튄 뒤 decel [m/s²]로 멈추는 공의 60 fps 위치 (벽은 y가 작은 쪽)."""
    t = np.arange(0.0, duration, 1.0 / FPS) + 0.003  # 충돌 시각이 표본과 겹치지 않게
    stop = v_out / decel
    y = np.where(
        t < t_hit,
        v_in * (t_hit - t),
        np.where(
            t < t_hit + stop,
            v_out * (t - t_hit) - 0.5 * decel * (t - t_hit) ** 2,
            0.5 * v_out * stop,
        ),
    )
    return t, y


def test_finds_inner_bounce_speed_and_rebound() -> None:
    t, y = bounce_track(v_in=0.3, v_out=0.15, decel=1.0)
    found = wall_bounce.find_bounces(t, y)
    assert len(found) == 1
    b = found[0]
    assert b.wall == "inner"
    assert b.v_in == pytest.approx(0.3, abs=0.01)
    # 되튄 거리 v_out² / (2·decel) = 11.25 mm. 충돌 표본은 벽에서 최대 한 프레임(5 mm)만큼 떨어져 있다
    assert 6.0 < b.rebound_mm < 12.0
    assert b.e == pytest.approx(0.5, abs=0.2)


def test_outer_wall_is_positive_direction() -> None:
    t, y = bounce_track(v_in=0.3, v_out=0.15, decel=1.0)
    found = wall_bounce.find_bounces(t, -y)
    assert [b.wall for b in found] == ["outer"]


def test_free_roll_apex_is_not_a_bounce() -> None:
    # 경사를 굴러 올라가다 멈춰 돌아오는 공: 꼭짓점에서 속도가 0이라 충돌이 아니다
    t = np.arange(0.0, 1.0, 1.0 / FPS)
    y = 0.2 * t - 0.25 * t**2
    assert wall_bounce.find_bounces(t, y) == []


def test_resting_ball_noise_is_not_a_bounce() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(0.0, 3.0, 1.0 / FPS)
    y = rng.normal(0.0, 0.001, t.size)  # 카메라 노이즈 1 mm
    assert wall_bounce.find_bounces(t, y) == []


def test_load_real_csv_uses_each_frame_once(tmp_path: Path) -> None:
    rows = [
        "t,ball_frame,ball_age,ball_meas_y",
        "0.000,10,0.004,100.0",
        "0.008,10,0.012,100.0",  # 같은 프레임: 빼야 한다
        "0.016,11,0.003,101.0",
        "0.024,12,0.002,",  # 공을 못 잰 프레임
        "0.032,13,0.001,103.0",
    ]
    path = tmp_path / "rows.csv"
    path.write_text("\n".join(rows) + "\n")
    t, y = wall_bounce.load_real_csv(path)
    assert t == pytest.approx([-0.004, 0.013, 0.031])
    assert y == pytest.approx([0.100, 0.101, 0.103])


def test_timeline_matches_tilt_speed_order() -> None:
    tl = wall_bounce.roll_timeline([5.0], rate_deg=10.0, hold_sec=3.0)
    assert [(a0, a1) for _, a0, a1 in tl] == [
        (0, 0),
        (0, 5),
        (5, 5),
        (5, 0),
        (0, -5),
        (-5, -5),
        (-5, 0),
        (0, 0),
    ]
    assert math.isclose(sum(d for d, _, _ in tl), 4 * 3.0 + 4 * 0.5)
