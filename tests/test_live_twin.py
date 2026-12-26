"""라이브 트윈: 메시지 읽기와 실물을 따라가는 모델 (twintilt/sim/live_twin.py)."""

from __future__ import annotations

import io
import json
import socket
import sys
import time

import numpy as np
import pytest
from PIL import Image

from twintilt.sim import live_twin
from twintilt.sim.fr5_render import MirrorRenderer
from twintilt.sim.live_twin import (
    SEAT_JOINTS_DEG,
    LiveMirror,
    LiveReceiver,
    parse_message,
)
from twintilt.sim.maze_gen import REAL_MAZE
from twintilt.sim.maze_model import REPO_ROOT, load_maze

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from live_twin_demo import LIFT_M, Demo


@pytest.fixture(scope="module")
def maze():
    return load_maze(REAL_MAZE)


def _play(mirror, demo, start, end):
    for t in np.arange(start, end + 1e-9, 0.1):
        mirror.apply(parse_message(json.dumps(demo.message(t)).encode()))
    return mirror.data.body("board").xpos.copy()


def _touching(mirror):
    """두 손끝과 손잡이 사이의 거리 [m]."""
    data = mirror.data
    return [
        np.linalg.norm(data.site(f"arm_{s}_grasp").xpos - data.site(f"grip_{s}").xpos)
        for s in ("l", "r")
    ]


@pytest.mark.parametrize("imu", [True, False])
def test_board_follows_the_hands_only_while_held(maze, imu):
    mirror, demo = LiveMirror(maze), Demo(imu)
    seat = mirror.pivot
    assert max(_touching(mirror)) < 0.014  # 신호가 오기 전
    # 손이 위에 있고 그리퍼가 열려 있다: 판은 받침 위, 공은 안 보인다
    np.testing.assert_allclose(_play(mirror, demo, 0, 0.5), mirror.seat)
    assert not mirror.held and min(_touching(mirror)) > 0.05
    assert mirror.model.geom("ball").rgba[3] == 0
    fingers = mirror.data.qpos[mirror._finger_qadr]
    np.testing.assert_allclose(fingers, 0, atol=1e-9)
    # 잡고 들었다
    np.testing.assert_allclose(
        _play(mirror, demo, 0.6, 6.5) - seat, (0, 0, LIFT_M), atol=1e-4
    )
    assert mirror.held and max(_touching(mirror)) < 0.014
    np.testing.assert_allclose(mirror.data.qpos[mirror._finger_qadr], 0.0026)
    # 기울인다: IMU가 없어도 관절각에서 같은 기울기가 나온다
    _play(mirror, demo, 6.6, 9.0)
    config_tilt = Demo(True).message(9.0)["tilt_deg"]
    assert np.abs(config_tilt).max() > 2
    np.testing.assert_allclose(np.degrees(mirror.tilt_rad), config_tilt, atol=0.01)
    board, ball = mirror.data.body("board"), mirror.data.body("ball")
    local = board.xmat.reshape(3, 3).T @ (ball.xpos - board.xpos)
    expected = demo.message(9.0)["ball"]
    np.testing.assert_allclose(
        local[:2] * 1000, (expected["x"], expected["y"]), atol=1e-6
    )
    assert mirror.model.geom("ball").rgba[3] == 1
    # 내려놓고 물러난다: 판은 놓은 자리에 남는다
    np.testing.assert_allclose(_play(mirror, demo, 9.1, 21.5), seat, atol=1e-4)
    assert not mirror.held and min(_touching(mirror)) > 0.05
    assert mirror.model.geom("ball").rgba[3] == 0


def _finger_gaps(mirror):
    """손잡이 옆면에서 두 손가락 안쪽 면까지의 거리 [m]. 음수면 파고들었다."""
    data, model = mirror.data, mirror.model
    gaps = []
    for s in ("l", "r"):
        half = model.geom(f"handle_{s}").size[1]
        for side in ("lf", "rf"):
            finger = f"arm_{s}_{side}"
            rotation = data.geom(finger).xmat.reshape(3, 3)
            reach = np.abs(rotation[1]) @ model.geom(finger).size
            offset = data.geom(finger).xpos[1] - data.geom(f"handle_{s}").xpos[1]
            gaps.append(abs(offset) - reach - half)
    return np.array(gaps)


def test_handles_sit_between_the_fingers(maze):
    def message(pct, holding, joints=SEAT_JOINTS_DEG):
        body = {"source": "x", "joints_deg": joints, "gripper_pct": [pct] * 2}
        return parse_message(json.dumps(body | {"holding": [holding] * 2}).encode())

    mirror = LiveMirror(maze)
    assert np.abs(_finger_gaps(mirror)).max() < 0.0015  # 신호가 오기 전: 문 모습
    mirror.apply(message(100, False))
    seat = mirror.seat
    np.testing.assert_allclose(mirror.data.body("board").xpos, seat)
    assert _finger_gaps(mirror).min() > 0.001  # 열림: 닿지 않는다
    assert max(_touching(mirror)) < 0.008  # 손잡이 높이도 맞다
    mirror.apply(message(87, True))
    assert np.abs(_finger_gaps(mirror)).max() < 0.0015  # 물었다: 옆면에 닿는다

    # 든 채로 신호가 끊긴 동안 내려놓았으면, 떠 있던 자리가 아니라 받침에 놓인 모습으로 돌아온다
    lifted = np.degrees(Demo(False).joints_rad(LIFT_M, np.zeros(2))).tolist()
    mirror.apply(message(87, True, lifted))
    assert mirror.data.body("board").xpos[2] > seat[2] + 0.01
    mirror.signal_lost()
    mirror.apply(message(100, False))
    np.testing.assert_allclose(mirror.data.body("board").xpos, seat, atol=1e-9)


def test_screen_opened_while_the_board_is_already_held(maze):
    mirror = LiveMirror(maze)
    message = Demo(imu=False).message(9.0)
    mirror.apply(parse_message(json.dumps(message).encode()))
    np.testing.assert_allclose(
        np.degrees(mirror.tilt_rad), Demo(True).message(9.0)["tilt_deg"], atol=0.01
    )
    # 팔 값이 끊기면 마지막 자세로 남는다
    joints = mirror.joints_rad.copy()
    mirror.apply(parse_message(b'{"source": "x"}'))
    np.testing.assert_array_equal(mirror.joints_rad, joints)
    assert not mirror.held


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b"[]",
        b"{}",
        b'{"source": "x", "joints_deg": [[1, 2], [3, 4]]}',
        b'{"source": "x", "tilt_deg": [NaN, 0]}',
        b'{"source": "x", "ball": {"x": 1, "y": 2}}',
        b'{"source": "x", "holding": [true]}',
    ],
)
def test_broken_messages_are_rejected(body):
    with pytest.raises(ValueError, match="형식"):
        parse_message(body)


# C++이 보내는 메시지. core/tests/test_live_message.cpp에 같은 글자가 있다
CPP_MESSAGE = (
    b'{"source":"live_reader","joints_deg":[[16.79,-108.6,-128.79,-31.01,91.05,17.29],'
    b'[-10.14,-69.59,123.88,-146.19,-89.01,-12.22]],"gripper_pct":[87,88],'
    b'"holding":[true,true],"tilt_deg":[1.5,-2.25],'
    b'"ball":{"x":112,"y":132.5,"vx":-40,"vy":0.5},"episode_sec":3.2}'
)
CPP_EMPTY_MESSAGE = (
    b'{"source":"live_reader","joints_deg":null,"gripper_pct":null,'
    b'"holding":[false,false],"tilt_deg":null,"ball":null,"episode_sec":null}'
)


def test_messages_from_cpp_are_read():
    sample = parse_message(CPP_MESSAGE)
    np.testing.assert_allclose(np.degrees(sample.joints_rad[:, 0]), (16.79, -10.14))
    np.testing.assert_allclose(sample.gripper_pct, (87, 88))
    assert sample.holding == (True, True)
    np.testing.assert_allclose(np.degrees(sample.tilt_rad), (1.5, -2.25))
    np.testing.assert_allclose(sample.ball_mm, (112, 132.5))
    np.testing.assert_allclose(sample.ball_vel_mmps, (-40, 0.5))
    assert sample.episode_sec == 3.2
    empty = parse_message(CPP_EMPTY_MESSAGE)
    assert empty.joints_rad is None and empty.ball_mm is None
    assert empty.tilt_rad is None and empty.holding == (False, False)


def test_grip_view_shows_the_fingers_moving(maze):
    """손가락은 한쪽에 2.5 mm만 움직인다. 그리퍼를 크게 보는 시점에서는 그 차이가 보여야 한다."""
    mirror = LiveMirror(maze)
    renderer = MirrorRenderer(mirror)
    camera = {"tilt": 82.0, "spin": 90.0, "zoom": 0.78}
    joints = np.degrees(mirror.joints_rad).tolist()
    changed = {}
    for target in ("board", "grip_r"):
        views = []
        for pct in (87, 100):
            body = {"source": "x", "joints_deg": joints, "gripper_pct": [pct, pct]}
            mirror.apply(parse_message(json.dumps(body).encode()))
            jpeg = renderer.render(camera, target)["view"]
            views.append(np.asarray(Image.open(io.BytesIO(jpeg)).convert("L"), int))
        changed[target] = np.count_nonzero(np.abs(views[1] - views[0]) > 12)
    assert changed["grip_r"] > 5000 and changed["grip_r"] > 10 * changed["board"]


def test_receiver_keeps_the_newest_and_forgets_old_messages(monkeypatch):
    receiver = LiveReceiver(port=0)
    assert receiver.latest() is None
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        for body in (b'{"source": "a"}', b'{"source": "b"}', b"broken"):
            sender.sendto(body, ("127.0.0.1", receiver.port))
    time.sleep(0.05)
    assert receiver.latest().source == "b"
    assert "형식" in receiver.last_error
    monkeypatch.setattr(live_twin, "STALE_SEC", 0.0)
    assert receiver.latest() is None
    receiver.close()


def _send(host: str, port: int, source: str) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        sender.bind((host, 0))
        sender.sendto(json.dumps({"source": source}).encode(), ("127.0.0.1", port))
    time.sleep(0.02)


def test_receiver_takes_only_the_named_pc():
    """다른 PC 대신 이 PC의 다른 주소(127.0.0.x)에서 보낸다."""
    receiver = LiveReceiver(0, allow_from="127.0.0.2")
    _send("127.0.0.3", receiver.port, "stranger")
    assert receiver.latest() is None and receiver.last_error is None
    for host in ("127.0.0.2", "127.0.0.1"):
        _send(host, receiver.port, host)
        assert receiver.latest().source == host
    receiver.close()
    with pytest.raises(ValueError):
        LiveReceiver(0, allow_from="other-pc")


def test_receiver_keeps_photos_apart_from_messages(monkeypatch):
    receiver = LiveReceiver(0)
    photo = live_twin.JPEG_START + b"photo"
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        sender.sendto(b'{"source": "run_real"}', ("127.0.0.1", receiver.port))
        sender.sendto(photo, ("127.0.0.1", receiver.port))
    time.sleep(0.02)
    assert receiver.latest().source == "run_real" and receiver.last_error is None
    assert receiver.latest_photo() == photo
    monkeypatch.setattr(live_twin, "STALE_SEC", 0.0)
    assert receiver.latest_photo() is None
    receiver.close()


def test_ball_from_the_camera_program_joins_the_arm_message():
    receiver = LiveReceiver(0)
    ball = {"x": 112, "y": 132, "vx": 0, "vy": 0}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:

        def send(**message):
            body = json.dumps(message).encode()
            sender.sendto(body, ("127.0.0.1", receiver.port))
            time.sleep(0.02)

        send(source="live_camera", ball=ball)
        assert receiver.latest() is None  # 카메라만으로는 로봇 신호가 아니다
        send(source="plate_ctl session")
        sample = receiver.latest()
        assert sample.source == "plate_ctl session"
        np.testing.assert_allclose(sample.ball_mm, (112, 132))
        # 스스로 공을 재는 run_real의 값이 우선한다
        send(source="run_real", ball=ball | {"x": 50})
        np.testing.assert_allclose(receiver.latest().ball_mm, (50, 132))
        send(source="live_camera", ball=None)
        send(source="plate_ctl session")
        assert receiver.latest().ball_mm is None
    receiver.close()
