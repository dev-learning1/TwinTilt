"""실물 실행 기록 읽기·재생 (twintilt/sim/real_replay.py)과 실측 배치의 화면용 모델."""

from __future__ import annotations

import csv
import os

import numpy as np
import pytest
import twintilt_core

from twintilt.sim.fr5_mirror import REAL_LEVEL_JOINTS_DEG, RealArmMirror
from twintilt.sim.maze_gen import REAL_MAZE
from twintilt.sim.maze_model import load_maze
from twintilt.sim.real_replay import COLUMNS, Recording, ReplayPlayer, find_episodes

PERIOD = 0.05


def _write_run(root, name, episodes=1, mtime=0, **columns):
    """1초짜리 판. t와 pitch는 0→1로 늘고, 관절은 수평 자세다."""
    run = root / name
    run.mkdir(parents=True)
    t = np.linspace(0, 1, 126)
    values = dict.fromkeys(COLUMNS, np.zeros_like(t))
    for name_, angle in zip(
        COLUMNS[1:13], np.ravel(REAL_LEVEL_JOINTS_DEG), strict=True
    ):
        values[name_] = np.full_like(t, angle)
    values |= {"t": t, "imu_pitch_f": t, "ball_est_x": t * 100, **columns}
    for number in range(1, episodes + 1):
        with (run / f"ep{number:03d}_cycles.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(values)
            writer.writerows(zip(*values.values(), strict=True))
    log = run / "episodes.csv"
    rows = [f"{n},success,1,0.9" for n in range(1, episodes + 1)]
    log.write_text("\n".join(["episode,outcome,success,duration_sec", *rows]) + "\n")
    os.utime(log, (mtime, mtime))
    return run


def test_lists_newest_run_first_and_skips_episodes_without_log(tmp_path):
    _write_run(tmp_path, "b-old", episodes=2, mtime=10)
    (_write_run(tmp_path, "a-new", episodes=2, mtime=20) / "ep002_cycles.csv").unlink()
    (tmp_path / "empty").mkdir()
    keys = [episode.key for episode in find_episodes(tmp_path)]
    assert keys == ["a-new/1", "b-old/1", "b-old/2"]


def test_recording_returns_the_last_measured_row(tmp_path):
    recording = Recording(_write_run(tmp_path, "run") / "ep001_cycles.csv")
    sample = recording.at(0.5)
    assert np.degrees(sample.tilt_rad[0]) == pytest.approx(0.5, abs=0.008)
    assert sample.ball_mm[0] == pytest.approx(50, abs=0.8)
    np.testing.assert_allclose(np.degrees(sample.joints_rad), REAL_LEVEL_JOINTS_DEG)
    history = np.degrees(recording.tilt_history_rad(1.0, 2.0, PERIOD))[:, 0]
    assert len(history) == 41
    assert np.all(history[:21] == 0)  # 시작 전은 첫 값
    assert history[-1] == pytest.approx(1.0)


def test_lost_ball_stays_but_missing_joints_are_rejected(tmp_path):
    ball = np.linspace(0, 100, 126)
    ball[50:80] = np.nan
    path = _write_run(tmp_path, "ball", ball_est_x=ball) / "ep001_cycles.csv"
    assert Recording(path).at(0.6).ball_mm[0] == pytest.approx(ball[49])
    joint = np.zeros(126)
    joint[3] = np.nan
    path = _write_run(tmp_path, "joint", measL1=joint) / "ep001_cycles.csv"
    with pytest.raises(ValueError, match="빈 행"):
        Recording(path)
    path.write_text("t,measL1\n0,0\n")
    with pytest.raises(ValueError, match="열이 없습니다"):
        Recording(path)


def test_player_stops_at_the_end_and_replays(tmp_path):
    with pytest.raises(FileNotFoundError):
        ReplayPlayer(tmp_path, PERIOD)
    _write_run(tmp_path, "run", episodes=2)
    player = ReplayPlayer(tmp_path, PERIOD)
    for _ in range(30):
        player.step()
    assert player.t == player.recording.end_sec
    assert player.paused
    player.resume()
    assert player.t == 0 and not player.paused
    player.paused = True
    player.seek(0.3)
    player.step()
    assert player.t == 0.3
    player.select("run/2")
    assert (player.episode.number, player.t, player.paused) == (2, 0.0, False)
    with pytest.raises(KeyError):
        player.select("../run/1")


def test_real_mirror_puts_both_hands_on_the_board():
    maze = load_maze(REAL_MAZE)
    mirror = RealArmMirror(maze)
    joints = np.radians(REAL_LEVEL_JOINTS_DEG)
    left, right = mirror.hand_positions(joints)
    assert np.linalg.norm(right - left) == pytest.approx(0.343, abs=0.003)
    tilt = np.radians((0.0, -3.0))
    mirror.update(joints, tilt, (0.05, -0.03, 0.02))
    board = mirror.data.body("board")
    rotation = board.xmat.reshape(3, 3)
    np.testing.assert_allclose(rotation, twintilt_core.board_rotation(tilt), atol=1e-6)
    ball = rotation.T @ (mirror.data.body("ball").xpos - board.xpos)
    np.testing.assert_allclose(ball, (0.05, -0.03, 0.02), atol=1e-6)
    for arm, side in (("arm_l", "l"), ("arm_r", "r")):
        grasp = mirror.data.site(f"{arm}_grasp").xpos
        gap = grasp - mirror.data.site(f"grip_{side}").xpos
        # 그리퍼 모델이 실물 TCP(150 mm)보다 13 mm 짧다
        np.testing.assert_allclose(gap, (0, 0, 0.013), atol=0.004)
