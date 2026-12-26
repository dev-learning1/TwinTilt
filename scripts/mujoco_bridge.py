"""MuJoCo 화면과 상태를 HTTP로 보낸다 (대시보드의 라이브 트윈, 실물 기록, 정책 재생).

    python scripts/mujoco_bridge.py                 # 정책 재생, http://127.0.0.1:8765
    python scripts/mujoco_bridge.py --checkpoint runs/ppo/env-v3/<실행>/checkpoints/best.zip
    python scripts/mujoco_bridge.py --replay captures/run_real   # 실물 실행 기록 재생
    python scripts/mujoco_bridge.py --live          # 실물의 지금 상태 (라이브 트윈)

정책 재생: 학습한 정책이 학습 환경에서 미로를 푼다. PPO(.zip)와 MAPPO(.pt)를 모두 읽는다.
고르는 순서: --checkpoint, 환경 변수 TWINTILT_POLICY, runs/에서 단계가 가장 높고 가장 최근인 best.
대시보드가 띄울 때는 환경 변수로 고른다. 물리는 학습 환경(가상 짐벌)이 계산하고, 팔은 IK로 따라간다.

기록 재생: run_real이 남긴 관절각·IMU 기울기·카메라 공 위치를 그대로 그린다. 물리를 계산하지 않는다.

라이브 트윈: 로봇 쪽 프로그램이 보내는 관절각·그리퍼·기울기·공 위치를 그대로 그린다
(메시지 형식은 twintilt/sim/live_twin.py). 신호가 없으면 마지막 모습에서 멈춘다.

- /view.mjpg  FR5 두 팔과 판 (시점은 /camera?tilt=&spin=&zoom=&target=board|grip_l|grip_r)
- /top.mjpg   판을 위에서 본 화면
- /real.mjpg  그때 찍은 실제 카메라 영상 (기록 재생에서 영상이 있는 판만)
- /state      판 기울기, 공 위치, 관절각 (JSON)
- /episodes   기록 목록 (JSON, 기록 재생에서만)
- /control    기록 재생 조작: ?episode=<실행>/<번호>, ?t=<초>, ?paused=0|1

실물 로봇에는 아무것도 보내지 않는다. 화면을 보는 쪽이 없으면 멈춘다.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

from twintilt.envs.env_multi import AGENTS
from twintilt.rl.playback import PolicyEpisodes, find_checkpoint
from twintilt.sim.fr5_mirror import DualArmMirror, RealArmMirror
from twintilt.sim.fr5_render import CAMERA_TARGETS, MirrorRenderer
from twintilt.sim.live_twin import LIVE_PORT, LiveMirror, LiveReceiver, LiveSample
from twintilt.sim.maze_gen import REAL_MAZE
from twintilt.sim.maze_model import REPO_ROOT, ball_pos_board_m, load_maze
from twintilt.sim.real_replay import ReplayPlayer, find_episodes

HISTORY_SEC = 10.0
IDLE_AFTER_SEC = 3.0


class PolicySource:
    """학습한 정책의 시뮬레이션. state는 dashboard/src/domain/mujoco.ts의 MujocoState다."""

    def __init__(self, episodes: PolicyEpisodes) -> None:
        self.episodes = episodes
        self.name = episodes.run
        self.period = episodes.period
        self.mirror = DualArmMirror(episodes.maze)
        self.images: dict[str, bytes] = {}
        self.history: deque[dict[str, float]] = deque(
            [{"pitch": 0.0, "roll": 0.0}],
            maxlen=int(HISTORY_SEC / episodes.period) + 1,
        )
        self.t = 0.0

    def step(self) -> dict:
        episodes, core = self.episodes, self.episodes.env.core
        episodes.step()
        self.t += self.period
        x, y, z = ball_pos_board_m(core.data)
        joints = self.mirror.update(core.tilt_rad(), (x, y, z))
        vx, vy = core.ball_vel_mps()[:2]
        tilt = _tilt(core.tilt_rad())
        self.history.append(tilt)
        ball = {"x": x * 1000, "y": y * 1000}
        return {
            "t": self.t,
            **tilt,
            "ball": ball,
            "velocity": {"x": float(vx) * 1000, "y": float(vy) * 1000},
            "simBall": ball,
            "episodeTime": core.step_count * episodes.period,
            "joints": _joints(np.array([joints[arm] for arm in AGENTS])),
            "history": list(self.history),
            "run": episodes.run,
            "stage": episodes.stage,
            "episodes": episodes.episodes,
            "successes": episodes.successes,
        }


class ReplaySource:
    """실물 실행 기록. state는 MujocoState에 replay를 더한 ReplayState다."""

    period = 0.05

    def __init__(self, root: Path) -> None:
        self.player = ReplayPlayer(root, self.period)
        self.name = str(root)
        self.maze = load_maze(REAL_MAZE)
        self.mirror = RealArmMirror(self.maze)
        # 렌더링하지 않고 그대로 보낼 화면. step이 채운다
        self.images: dict[str, bytes] = {}
        # HTTP 스레드의 조작과 재생 스레드의 스텝이 겹치지 않게 한다
        self._lock = threading.Lock()

    def episodes(self) -> list[dict]:
        return [
            {
                "key": item.key,
                "run": item.run,
                "number": item.number,
                "outcome": item.outcome,
                "success": item.success,
                "duration": item.duration_sec,
            }
            for item in find_episodes(self.player.root)
        ]

    def control(self, query: dict[str, list[str]]) -> None:
        """
        Raises:
            KeyError: 없는 판일 때.
            ValueError: 값이 숫자가 아니거나 기록을 읽지 못할 때.
        """
        with self._lock:
            if "episode" in query:
                self.player.select(query["episode"][0])
            if "t" in query:
                t = float(query["t"][0])
                if not math.isfinite(t):
                    raise ValueError(f"시각이 숫자가 아닙니다: {t}")
                self.player.seek(t)
            if "paused" in query:
                if query["paused"][0] == "1":
                    self.player.paused = True
                else:
                    self.player.resume()

    def step(self) -> dict:
        with self._lock:
            player = self.player
            sample = player.step()
            photo = player.camera_jpeg()
            episode, t, paused = player.episode, player.t, player.paused
            end = player.recording.end_sec
            history = player.recording.tilt_history_rad(t, HISTORY_SEC, self.period)
        self.images = {"real": photo} if photo else {}
        x, y = (float(value) for value in sample.ball_mm)
        vx, vy = (float(value) for value in sample.ball_vel_mmps)
        drop, measured = self.mirror.drop, sample.ball_mm / 1000
        drawn = drop.update(t, measured if sample.ball_seen else None)
        self.mirror.show_ball(drawn is not None or not drop.dropped)
        if drawn is None:  # 가려진 공은 마지막 위치에 둔다
            drawn = np.array([*measured, self.maze.ball_radius_m])
        self.mirror.update(sample.joints_rad, sample.tilt_rad, drawn)
        ball = {"x": x, "y": y}
        return {
            "t": t,
            **_tilt(sample.tilt_rad),
            "ball": ball,
            "velocity": {"x": vx, "y": vy},
            "simBall": ball,
            # 판이 끝난 뒤 수평으로 되돌리는 동안에는 멈춘다
            "episodeTime": min(t, episode.duration_sec),
            "joints": _joints(sample.joints_rad),
            "history": [_tilt(row) for row in history],
            "run": episode.run,
            "stage": 3,
            "episodes": 1,
            "successes": int(episode.success),
            "replay": {
                "key": episode.key,
                "number": episode.number,
                "outcome": episode.outcome,
                "success": episode.success,
                "duration": episode.duration_sec,
                "end": end,
                "paused": paused,
                "video": photo is not None,
            },
        }


class LiveSource:
    """실물의 지금 상태. state는 MujocoState에 live를 더한 LiveState다."""

    period = 0.05

    def __init__(self, port: int, allow_from: str | None = None) -> None:
        """
        Raises:
            OSError: 포트를 다른 브리지가 쓰고 있을 때.
            ValueError: allow_from이 IPv4 주소가 아닐 때.
        """
        self.receiver = LiveReceiver(port, allow_from)
        self.name = f"udp:{self.receiver.port}"
        self.mirror = LiveMirror(load_maze(REAL_MAZE))
        self.images: dict[str, bytes] = {}
        self.history: deque[dict[str, float]] = deque(
            [{"pitch": 0.0, "roll": 0.0}] * 2,
            maxlen=int(HISTORY_SEC / self.period) + 1,
        )
        self.t = 0.0

    def step(self) -> dict:
        self.t += self.period
        mirror, sample = self.mirror, self.receiver.latest()
        photo = self.receiver.latest_photo()
        self.images = {"real": photo} if photo else {}
        if sample:
            mirror.apply(sample)
            self.history.append(_tilt(mirror.tilt_rad))
        else:
            mirror.signal_lost()
        seen = sample is not None and sample.ball_mm is not None
        x, y = map(float, sample.ball_mm) if seen else (0.0, 0.0)
        vx, vy = map(float, sample.ball_vel_mmps) if seen else (0.0, 0.0)
        imu = sample is not None and sample.tilt_rad is not None
        return {
            "t": self.t,
            **_tilt(mirror.tilt_rad),
            "ball": {"x": x, "y": y},
            "velocity": {"x": vx, "y": vy},
            "simBall": {"x": x, "y": y},
            "episodeTime": (sample and sample.episode_sec) or 0.0,
            "joints": _joints(mirror.joints_rad),
            "history": list(self.history),
            "run": sample.source if sample else "",
            "stage": 3,
            "episodes": 0,
            "successes": 0,
            "live": {
                "connected": sample is not None,
                "arms": sample is not None and sample.joints_rad is not None,
                "held": mirror.held,
                "grippers": _grippers(sample),
                "ballSeen": seen,
                "camera": photo is not None,
                "tiltFrom": "imu" if imu else "joints",
                "running": sample is not None and sample.episode_sec is not None,
                "error": self.receiver.last_error,
            },
        }


def _grippers(sample: LiveSample | None) -> dict[str, dict] | None:
    """대시보드의 L, R → 열린 정도 [%]와 물었는지."""
    if sample is None or sample.gripper_pct is None:
        return None
    pairs = zip(("L", "R"), sample.gripper_pct, sample.holding, strict=True)
    return {side: {"pct": float(pct), "held": held} for side, pct, held in pairs}


def _tilt(tilt_rad: np.ndarray) -> dict[str, float]:
    pitch, roll = np.degrees(tilt_rad)
    return {"pitch": float(pitch), "roll": float(roll)}


def _joints(joints_rad: np.ndarray) -> dict[str, list[float]]:
    """(2,6) arm_l, arm_r [rad] → 대시보드의 L, R [deg]."""
    return dict(zip(("L", "R"), np.degrees(joints_rad).tolist(), strict=True))


class Frames:
    """시뮬레이션 스레드가 쓰고 HTTP 스레드가 읽는 최신 화면·상태와 시점."""

    def __init__(self) -> None:
        self.changed = threading.Condition()
        self.seq = 0
        self.images: dict[str, bytes] = {}
        self.state: dict = {}
        self.camera = {"tilt": 52.0, "spin": -28.0, "zoom": 0.78}
        self.target = "board"
        self.last_request = time.monotonic()

    def publish(self, images: dict[str, bytes], state: dict) -> None:
        with self.changed:
            self.seq += 1
            self.images, self.state = images, state
            self.changed.notify_all()

    def wait_newer(self, seq: int) -> int:
        """seq보다 새 화면이 나올 때까지 (최대 1초) 기다리고 지금 번호를 돌려준다."""
        self.last_request = time.monotonic()
        with self.changed:
            self.changed.wait_for(lambda: self.seq > seq, timeout=1.0)
            return self.seq


def simulate(source: PolicySource | ReplaySource | LiveSource, frames: Frames) -> None:
    """실시간 속도로 진행하며 화면을 만든다. 렌더러를 쓰므로 한 스레드에서만 부른다."""
    renderer = MirrorRenderer(source.mirror)
    # 브리지를 다시 띄우면 바뀐다. 화면은 이 값으로 영상을 다시 연결한다
    instance = time.time_ns() // 1_000_000
    next_tick = time.monotonic()
    while True:
        if time.monotonic() - frames.last_request > IDLE_AFTER_SEC and frames.seq:
            time.sleep(0.1)
            next_tick = time.monotonic()
            continue
        state = {"instance": instance, **source.step()}
        frames.publish(
            renderer.render(frames.camera, frames.target) | source.images, state
        )
        next_tick += source.period
        delay = next_tick - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:
            next_tick = time.monotonic()


def make_handler(
    frames: Frames, source: PolicySource | ReplaySource | LiveSource
) -> type[BaseHTTPRequestHandler]:
    replay = source if isinstance(source, ReplaySource) else None

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            url = urlsplit(self.path)
            name = url.path.strip("/")
            if name == "state":
                frames.wait_newer(0)
                self._send("application/json", json.dumps(frames.state).encode())
            elif name in ("view.mjpg", "top.mjpg", "real.mjpg"):
                self._stream(name.split(".")[0])
            elif name == "camera":
                self._set_camera(parse_qs(url.query))
            elif name == "episodes" and replay:
                self._send("application/json", json.dumps(replay.episodes()).encode())
            elif name == "control" and replay:
                self._control(parse_qs(url.query))
            else:
                self.send_error(404)

        def _send(self, content_type: str, body: bytes) -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _set_camera(self, query: dict[str, list[str]]) -> None:
            try:
                values = {key: float(query[key][0]) for key in frames.camera}
            except (KeyError, ValueError):
                values = None
            target = query.get("target", ["board"])[0]
            finite = values is not None and all(map(math.isfinite, values.values()))
            if not finite or target not in CAMERA_TARGETS:
                self.send_error(400)
                return
            frames.camera, frames.target = values, target
            self._send("text/plain", b"ok")

        def _control(self, query: dict[str, list[str]]) -> None:
            try:
                replay.control(query)
            except (KeyError, ValueError) as error:
                print(f"조작 실패: {error}", file=sys.stderr, flush=True)
                self.send_error(400)
                return
            self._send("text/plain", b"ok")

        def _stream(self, image: str) -> None:
            self.send_response(200)
            self.send_header(
                "Content-Type", "multipart/x-mixed-replace; boundary=frame"
            )
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seq = 0
            try:
                while True:
                    seq = frames.wait_newer(seq)
                    body = frames.images.get(image)
                    if body:
                        head = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(body)}\r\n\r\n"
                        self.wfile.write(head.encode() + body + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args: object) -> None:
            pass

    return Handler


def _exit_when_stdin_closes() -> None:
    sys.stdin.buffer.read()
    os._exit(0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=os.environ.get("TWINTILT_POLICY") or None,
        help="정책 파일(.zip, .pt). 기본: TWINTILT_POLICY, 없으면 가장 높은 단계의 새 best",
    )
    parser.add_argument(
        "--live",
        type=int,
        nargs="?",
        const=LIVE_PORT,
        help=f"정책 대신 실물의 지금 상태를 이 UDP 포트에서 받는다 (기본 {LIVE_PORT})",
    )
    parser.add_argument(
        "--live-from",
        default=os.environ.get("TWINTILT_LIVE_FROM") or None,
        help="--live에서 신호를 받을 다른 PC의 IP. 기본: TWINTILT_LIVE_FROM, 없으면 이 PC에서만",
    )
    parser.add_argument(
        "--replay",
        type=Path,
        help="정책 대신 재생할 실물 기록 폴더 (captures/run_real)",
    )
    parser.add_argument("--port", type=int, default=8765, help="0이면 빈 포트")
    parser.add_argument(
        "--exit-with-stdin", action="store_true", help="표준 입력이 닫히면 끝낸다"
    )
    args = parser.parse_args()
    try:
        if args.live is not None:
            source = LiveSource(args.live, args.live_from)
        elif args.replay:
            source = ReplaySource(args.replay)
        else:
            checkpoint = args.checkpoint or find_checkpoint(REPO_ROOT / "runs")
            source = PolicySource(PolicyEpisodes(checkpoint))
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
    frames = Frames()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(frames, source))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if args.exit_with_stdin:
        threading.Thread(target=_exit_when_stdin_closes, daemon=True).start()
    print(f"PORT {server.server_address[1]} {source.name}", flush=True)
    simulate(source, frames)


if __name__ == "__main__":
    main()
