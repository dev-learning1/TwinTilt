"""학습한 정책으로 MuJoCo를 실시간 실행하고, 영상과 상태를 HTTP로 보낸다 (대시보드 라이브 트윈).

    python scripts/mujoco_bridge.py                 # http://127.0.0.1:8765
    python scripts/mujoco_bridge.py --checkpoint runs/ppo/env-v3/<실행>/checkpoints/best.zip

정책은 PPO(.zip)와 MAPPO(.pt)를 모두 읽는다. 고르는 순서: --checkpoint, 환경 변수 TWINTILT_POLICY,
runs/에서 단계가 가장 높고 가장 최근인 best. 대시보드가 띄울 때는 환경 변수로 고른다.

- /view.mjpg  FR5 두 팔과 판 (시점은 /camera?tilt=&spin=&zoom=)
- /top.mjpg   판을 위에서 본 화면
- /state      판 기울기, 공 위치, 관절각 (JSON)

물리는 학습 환경(가상 짐벌)이 계산하고, 화면의 팔은 그 판 자세를 IK로 따라간다.
실물 로봇에는 아무것도 보내지 않는다. 화면을 보는 쪽이 없으면 시뮬레이션을 멈춘다.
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
from twintilt.sim.fr5_mirror import DualArmMirror
from twintilt.sim.fr5_render import MirrorRenderer
from twintilt.sim.maze_model import REPO_ROOT, ball_pos_board_m

HISTORY_SEC = 10.0
IDLE_AFTER_SEC = 3.0


class Telemetry:
    """대시보드가 읽는 상태(dashboard/src/domain/mujoco.ts)를 만든다."""

    def __init__(self, episodes: PolicyEpisodes) -> None:
        self.episodes = episodes
        self.history: deque[dict[str, float]] = deque(
            [{"pitch": 0.0, "roll": 0.0}],
            maxlen=int(HISTORY_SEC / episodes.period) + 1,
        )
        self.t = 0.0
        # 브리지를 다시 띄우면 바뀐다. 화면은 이 값으로 영상을 다시 연결한다
        self.instance = time.time_ns() // 1_000_000

    def state(self, joints: dict[str, np.ndarray]) -> dict:
        """스텝 한 번 뒤에 부른다."""
        episodes, core = self.episodes, self.episodes.env.core
        self.t += episodes.period
        pitch, roll = np.degrees(core.tilt_rad())
        tilt = {"pitch": float(pitch), "roll": float(roll)}
        self.history.append(tilt)
        x, y, _ = ball_pos_board_m(core.data)
        vx, vy = core.ball_vel_mps()[:2]
        ball = {"x": x * 1000, "y": y * 1000}
        return {
            "instance": self.instance,
            "t": self.t,
            **tilt,
            "ball": ball,
            "velocity": {"x": float(vx) * 1000, "y": float(vy) * 1000},
            "simBall": ball,
            "episodeTime": core.step_count * episodes.period,
            "joints": {
                side: np.degrees(joints[arm]).tolist()
                for arm, side in zip(AGENTS, ("L", "R"), strict=True)
            },
            "history": list(self.history),
            "run": episodes.run,
            "stage": episodes.stage,
            "episodes": episodes.episodes,
            "successes": episodes.successes,
        }


class Frames:
    """시뮬레이션 스레드가 쓰고 HTTP 스레드가 읽는 최신 화면·상태와 시점."""

    def __init__(self) -> None:
        self.changed = threading.Condition()
        self.seq = 0
        self.images: dict[str, bytes] = {}
        self.state: dict = {}
        self.camera = {"tilt": 52.0, "spin": -28.0, "zoom": 0.78}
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


def simulate(episodes: PolicyEpisodes, frames: Frames) -> None:
    """실시간 속도로 진행하며 화면을 만든다. 렌더러를 쓰므로 한 스레드에서만 부른다."""
    mirror = DualArmMirror(episodes.maze)
    renderer = MirrorRenderer(mirror)
    telemetry = Telemetry(episodes)
    next_tick = time.monotonic()
    while True:
        if time.monotonic() - frames.last_request > IDLE_AFTER_SEC and frames.seq:
            time.sleep(0.1)
            next_tick = time.monotonic()
            continue
        episodes.step()
        core = episodes.env.core
        joints = mirror.update(core.tilt_rad(), ball_pos_board_m(core.data))
        frames.publish(renderer.render(frames.camera), telemetry.state(joints))
        next_tick += episodes.period
        delay = next_tick - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:
            next_tick = time.monotonic()


def make_handler(frames: Frames) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            url = urlsplit(self.path)
            name = url.path.strip("/")
            if name == "state":
                frames.wait_newer(0)
                self._send("application/json", json.dumps(frames.state).encode())
            elif name in ("view.mjpg", "top.mjpg"):
                self._stream(name.split(".")[0])
            elif name == "camera":
                self._set_camera(parse_qs(url.query))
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
            if values is None or not all(map(math.isfinite, values.values())):
                self.send_error(400)
                return
            frames.camera = values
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
    parser.add_argument("--port", type=int, default=8765, help="0이면 빈 포트")
    parser.add_argument(
        "--exit-with-stdin", action="store_true", help="표준 입력이 닫히면 끝낸다"
    )
    args = parser.parse_args()
    try:
        checkpoint = args.checkpoint or find_checkpoint(REPO_ROOT / "runs")
        episodes = PolicyEpisodes(checkpoint)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from error
    frames = Frames()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(frames))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if args.exit_with_stdin:
        threading.Thread(target=_exit_when_stdin_closes, daemon=True).start()
    print(f"PORT {server.server_address[1]} {episodes.run}", flush=True)
    simulate(episodes, frames)


if __name__ == "__main__":
    main()
