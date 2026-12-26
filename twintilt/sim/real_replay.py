"""실물 실행 기록(run_real의 captures/run_real/<실행>)을 읽어 시간 순서로 다시 보여 준다."""

from __future__ import annotations

import csv
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SIDES = ("L", "R")
JOINT_COLUMNS = [[f"meas{side}{i}" for i in range(1, 7)] for side in SIDES]
TILT_COLUMNS = ["imu_pitch_f", "imu_roll_f"]
BALL_COLUMNS = ["ball_est_x", "ball_est_y", "ball_est_vx", "ball_est_vy"]
COLUMNS = ["t", *JOINT_COLUMNS[0], *JOINT_COLUMNS[1], *TILT_COLUMNS, *BALL_COLUMNS]
FRAME_COLUMN = "ball_frame"
AGE_COLUMN = "ball_since_meas"
# 추정은 공을 놓친 뒤에도 마지막 속도로 나아간다. 이보다 오래 재지 못했으면 안 보이는 것으로 본다
MAX_BALL_AGE_SEC = 0.1


@dataclass(frozen=True)
class Episode:
    """기록 한 판. outcome·duration_sec은 episodes.csv의 값이다."""

    run: str
    number: int
    outcome: str
    success: bool
    duration_sec: float
    path: Path

    @property
    def key(self) -> str:
        return f"{self.run}/{self.number}"


def find_episodes(root: Path) -> list[Episode]:
    """root 아래의 모든 판. 최근 실행부터, 한 실행 안에서는 번호 순서.

    실행 폴더 이름이 날짜로 시작하지만 뒤에 붙는 글자는 제각각이라 기록 파일의 시각으로 정렬한다.
    """
    logs = sorted(
        root.glob("*/episodes.csv"), key=lambda path: path.stat().st_mtime, reverse=True
    )
    found = []
    for log in logs:
        with log.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                number = int(row["episode"])
                path = log.parent / f"ep{number:03d}_cycles.csv"
                if path.is_file():
                    found.append(
                        Episode(
                            run=log.parent.name,
                            number=number,
                            outcome=row["outcome"],
                            success=row["success"] == "1",
                            duration_sec=float(row["duration_sec"]),
                            path=path,
                        )
                    )
    return found


@dataclass(frozen=True)
class Sample:
    """한 순간의 측정값."""

    joints_rad: np.ndarray  # (2,6) arm_l, arm_r
    tilt_rad: np.ndarray  # (2,) IMU pitch, roll
    ball_mm: np.ndarray  # (2,) 카메라로 추정한 공 위치 (판 좌표)
    ball_vel_mmps: np.ndarray  # (2,)
    ball_seen: bool  # False면 공은 마지막으로 본 값이다


class Recording:
    """기록 한 판의 측정값. 시각은 판 시작이 0초다."""

    def __init__(self, path: Path) -> None:
        """
        Raises:
            ValueError: 필요한 열이 없거나 값이 비어 있을 때.
        """
        with path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            missing = [
                name for name in COLUMNS if name not in (reader.fieldnames or [])
            ]
            if missing:
                raise ValueError(f"{path}: 열이 없습니다 {missing}")
            names = [*COLUMNS, FRAME_COLUMN, AGE_COLUMN]
            rows = [[float(row.get(name) or "nan") for name in names] for row in reader]
        if not rows:
            raise ValueError(f"{path}: 기록이 비어 있습니다")
        values = np.array(rows)
        values, age = values[:, :-1], values[:, -1]
        values[age > MAX_BALL_AGE_SEC, 15:19] = np.nan
        self._ball_seen = np.isfinite(values[:, 15:17]).all(axis=1)
        # 공은 가려지면 추정이 끊길 수 있다. 그동안은 마지막 위치에 둔다
        for column in range(len(COLUMNS) - len(BALL_COLUMNS), values.shape[1]):
            _hold_last(values[:, column])
        if not np.isfinite(values).all():
            raise ValueError(f"{path}: 관절이나 IMU 값이 빈 행이 있습니다")
        self.t = values[:, 0]
        self._joints = np.radians(values[:, 1:13]).reshape(-1, 2, 6)
        self._tilt = np.radians(values[:, 13:15])
        self._ball = values[:, 15:17]
        self._velocity = values[:, 17:19]
        self._frame = values[:, 19].astype(int)

    @property
    def end_sec(self) -> float:
        return float(self.t[-1])

    def _index(self, t: np.ndarray | float) -> np.ndarray:
        """t에 이미 잰 마지막 행."""
        return np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, None)

    def at(self, t: float) -> Sample:
        i = int(self._index(t))
        return Sample(
            self._joints[i],
            self._tilt[i],
            self._ball[i],
            self._velocity[i],
            bool(self._ball_seen[i]),
        )

    def camera_frame(self, t: float) -> int:
        """t에 공 위치를 구한 카메라 프레임의 번호."""
        return int(self._frame[self._index(t)])

    def tilt_history_rad(self, t: float, window_sec: float, period_sec: float):
        """t까지 window_sec 동안의 (n,2) 기울기, 오래된 것부터. 시작 전은 첫 값으로 채운다."""
        count = round(window_sec / period_sec) + 1
        return self._tilt[self._index(np.linspace(t - window_sec, t, count))]


def _hold_last(column: np.ndarray) -> None:
    """NaN을 바로 앞의 값으로 채운다. 맨 앞이 비면 처음 나오는 값, 모두 비면 0."""
    good = np.flatnonzero(np.isfinite(column))
    if len(good) == 0:
        column[:] = 0.0
        return
    last = np.searchsorted(good, np.arange(len(column)), side="right") - 1
    column[:] = column[good[np.clip(last, 0, None)]]


class EpisodeVideo:
    """run_real --video가 남긴 카메라 영상(MJPG AVI). 프레임을 풀지 않고 JPEG 그대로 꺼낸다."""

    def __init__(self, path: Path) -> None:
        """
        Raises:
            OSError: 영상이나 프레임 목록이 없을 때.
            ValueError: 형식이 다르거나 프레임 목록과 수가 다를 때.
        """
        self.path = path
        with Path(f"{path}.frames.csv").open(newline="", encoding="utf-8") as file:
            self._frames = [int(row["frame"]) for row in csv.DictReader(file)]
        self._chunks = _avi_frames(path)
        if not self._frames or len(self._chunks) != len(self._frames):
            raise ValueError(
                f"{path}: 영상은 {len(self._chunks)}장인데 프레임 목록은 {len(self._frames)}장입니다"
            )

    def jpeg(self, frame: int) -> bytes:
        """카메라 프레임 번호가 frame이거나 그 바로 앞인 장면. 영상은 카메라보다 드문드문 남는다."""
        i = max(int(np.searchsorted(self._frames, frame, side="right")) - 1, 0)
        offset, size = self._chunks[i]
        with self.path.open("rb") as file:
            file.seek(offset)
            return file.read(size)


def _avi_frames(path: Path) -> list[tuple[int, int]]:
    """AVI의 색인(idx1)에서 영상 프레임마다 (파일에서의 위치, 크기)."""
    movi = None
    with path.open("rb") as file:
        if file.read(12)[8:] != b"AVI ":
            raise ValueError(f"{path}: AVI 파일이 아닙니다")
        while len(head := file.read(8)) == 8:
            name, size = struct.unpack("<4sI", head)
            start = file.tell()
            if name == b"LIST" and file.read(4) == b"movi":
                movi = start
            elif name == b"idx1" and movi is not None:
                entries = struct.iter_unpack("<4sIII", file.read(size // 16 * 16))
                return [
                    (movi + offset + 8, length)
                    for chunk, _, offset, length in entries
                    if chunk == b"00dc"
                ]
            file.seek(start + size + size % 2)
    raise ValueError(f"{path}: 색인이 없습니다 (기록이 중간에 끊긴 영상)")


def _open_video(path: Path) -> EpisodeVideo | None:
    """영상 없이 기록한 판이면 None. 읽지 못하는 영상은 알리고 없는 것으로 본다."""
    if not path.is_file():
        return None
    try:
        return EpisodeVideo(path)
    except (OSError, ValueError) as error:
        print(f"영상을 읽지 못했습니다: {error}", file=sys.stderr, flush=True)
        return None


class ReplayPlayer:
    """기록을 실제 속도로 재생한다. 끝까지 가면 멈춘다."""

    def __init__(self, root: Path, period_sec: float) -> None:
        """
        Raises:
            FileNotFoundError: 기록이 없을 때.
        """
        self.root = root
        self.period = period_sec
        episodes = find_episodes(root)
        if not episodes:
            raise FileNotFoundError(f"{root}에 실물 실행 기록이 없습니다")
        self.select(episodes[0].key)

    def select(self, key: str) -> None:
        """그 판을 처음부터 재생한다.

        Raises:
            KeyError: 없는 판일 때.
            ValueError: 기록을 읽지 못할 때.
        """
        episode = {item.key: item for item in find_episodes(self.root)}[key]
        self.recording = Recording(episode.path)
        self.video = _open_video(episode.path.with_name(f"ep{episode.number:03d}.avi"))
        self.episode = episode
        self.t = 0.0
        self.paused = False

    def seek(self, t: float) -> None:
        self.t = min(max(t, 0.0), self.recording.end_sec)

    def resume(self) -> None:
        """이어서 재생한다. 끝에 있으면 처음부터 재생한다."""
        if self.t >= self.recording.end_sec:
            self.t = 0.0
        self.paused = False

    def camera_jpeg(self) -> bytes | None:
        """지금 시각의 실제 카메라 화면. 영상이 없는 판이면 None."""
        if self.video is None:
            return None
        return self.video.jpeg(self.recording.camera_frame(self.t))

    def step(self) -> Sample:
        if not self.paused:
            self.seek(self.t + self.period)
            self.paused = self.t >= self.recording.end_sec
        return self.recording.at(self.t)
