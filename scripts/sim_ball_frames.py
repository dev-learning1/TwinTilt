"""공 추적 시뮬레이션 시험용 영상을 만든다 (실제 미로, 실물 카메라 자리).

MuJoCo로 판을 기울여 공을 굴리고, 실물 D435와 같은 자리·각도의 카메라로 60 fps 영상을 렌더링한다.
C++ ball_replay가 이 폴더를 읽어 run_real과 같은 경로(ArUco 판 자세 → 투영 → BallTracker)로 공을 찾고
정답과 비교한다. 저장소 루트에서 실행:

    python scripts/sim_ball_frames.py --out <폴더> [--scenario roll|exit|all]

폴더마다 frame_NNNN.png, truth.csv(프레임 시각·정답 위치·공이 보이는지), intrinsics.json(calib 형식)을 쓴다.

장면
- roll: 입구에서 출발해 판을 ±4~6°로 번갈아 기울인다. 공이 벽에 부딪히고 칸막이 옆을 지나며 가려진다
- wall: 칸막이 윗면에 붙은 공을 칸막이를 따라 굴린다 (실물 A 자리와 비교)
- exit: 출구 옆에서 출구 쪽으로 기울인다. 공 중심이 출구 반경 안에 들어오면 구멍에 빠진 것으로 보고 숨긴다

시뮬레이션과 실물의 차이
- 카메라 자세는 12.20 실물 영상(tests/data/ball_real/corner_tl_lit.jpg)에서 ArUco로 구한 값이다
- 렌즈는 왜곡이 없고 주점이 영상 중심이다 (실물 fx 599.3, cx 441.5와 조금 다르다)
- 벽은 실물처럼 흰색으로 그린다. 왼쪽 손잡이는 주황색이라 판 밖 주황 물체 역할을 한다
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "data"))

from make_board_pose_data import add_marker

from twintilt.sim.maze_model import (
    BOARD_BODY,
    ball_pos_board_m,
    build_spec,
    load_maze,
    reset_ball,
)

MAZE_YAML = ROOT / "configs" / "mazes" / "real.yaml"
MARKERS_YAML = ROOT / "configs" / "board_markers.yaml"
WIDTH, HEIGHT = 848, 480
FOCAL_PX = 599.5
FPS = 60.0
TILT_RATE_DEG_PER_SEC = 20.0  # 정책의 최대 기울기 속도 (configs/env.yaml)

# 판 → OpenCV 카메라 변환 (12.20 실물, corner_tl_lit.jpg). 판 좌표계 원점은 판 안쪽 바닥 가운데
REAL_R = np.array(
    [
        [0.99093, -0.13432, 0.00386],
        [-0.13199, -0.97832, -0.15958],
        [0.02521, 0.15762, -0.98718],
    ]
)
REAL_T = np.array([-0.01551, 0.02229, 0.69989])

WHITE = [0.93, 0.93, 0.92, 1.0]

# 장면: 출발점 [m]과 (pitch, roll, 유지 시간) 목록 [°, °, s]
SCENARIOS = {
    "roll": {
        "start": "start",
        "steps": [
            (0, 0, 0.3),
            (0, -5, 1.2),
            (-5, 0, 1.0),
            (0, 5, 0.8),
            (5, -4, 1.0),
            (-6, -3, 1.2),
            (0, 0, 0.5),
        ],
    },
    # 12.20 실물 A 자리: 칸막이 "9 가로"(y = 0.100) 윗면에 붙은 공. 실물은 가려짐 때문에 y가 약 4.5 mm 크게 나왔다.
    # 붙인 채 x로 굴려 칸막이 옆을 지나는 동안의 치우침을 본다
    "wall": {
        "start": (-0.004, 0.130),
        "steps": [(0, 0, 0.2), (0, -4, 1.0), (4, -4, 0.8), (-4, -4, 1.2), (0, -4, 0.5)],
    },
    "exit": {
        "start": (-0.085, -0.120),
        "steps": [(0, 0, 0.3), (-4, -1, 2.0), (0, 0, 1.0)],
    },
}


def build_model() -> mujoco.MjModel:
    maze = load_maze(MAZE_YAML)
    spec = build_spec(maze)
    markers = yaml.safe_load(MARKERS_YAML.read_text(encoding="utf-8"))
    for marker in markers["markers"]:
        add_marker(spec.body(BOARD_BODY), marker, markers["marker_size_m"])
    # 실물 방처럼 주변광을 넣어 벽 옆면이 검게 나오지 않게 하고, 흰 판이 포화되지 않게 위 조명을 줄인다
    spec.visual.headlight.ambient = [0.3, 0.3, 0.3]
    spec.visual.headlight.diffuse = [0.15, 0.15, 0.15]
    for light in spec.lights:
        light.diffuse = [0.3, 0.3, 0.3]
    for geom in spec.geoms:
        if geom.name.startswith(("outer_", "wall_")):
            geom.rgba = WHITE

    # 실물 카메라 자리: 판 원점(수평일 때 world (0, 0, 짐벌 높이))에서 본 카메라 위치와 축
    origin = np.array([0.0, 0.0, spec.body("gimbal").pos[2]])
    camera = spec.camera("top")
    camera.pos = (origin - REAL_R.T @ REAL_T).tolist()
    x_axis = REAL_R[0]
    y_axis = -REAL_R[1]  # MuJoCo 카메라 y는 위, OpenCV y는 아래
    camera.alt.xyaxes = [*x_axis, *y_axis]
    camera.fovy = math.degrees(2 * math.atan(HEIGHT / 2 / FOCAL_PX))
    return spec.compile()


def tilt_targets(steps):
    """(pitch, roll, 유지 시간) 목록을 시각별 목표 각도로 바꾼다. 바뀔 때는 20°/s로 움직인다."""
    t = 0.0
    current = np.zeros(2)
    out = []
    for pitch, roll, hold in steps:
        target = np.array([pitch, roll], dtype=float)
        move = float(np.max(np.abs(target - current))) / TILT_RATE_DEG_PER_SEC
        out.append((t, t + move, current.copy(), target))
        t += move + hold
        current = target
    return out, t


def target_at(segments, t: float) -> np.ndarray:
    for t0, t1, a, b in segments:
        if t < t1:
            return a + (b - a) * max(0.0, (t - t0) / (t1 - t0)) if t1 > t0 else b
        last = b
    return last


def run(name: str, out: Path) -> None:
    scenario = SCENARIOS[name]
    maze = load_maze(MAZE_YAML)
    model = build_model()
    data = mujoco.MjData(model)
    start = maze.start_m if scenario["start"] == "start" else scenario["start"]
    reset_ball(model, data, tuple(start))
    segments, duration = tilt_targets(scenario["steps"])
    ball_geom = model.geom("ball").id
    exit_xy = np.array(maze.exit_m)
    fallen = False

    out.mkdir(parents=True, exist_ok=True)
    (out / "intrinsics.json").write_text(
        json.dumps(
            {
                "image_width": WIDTH,
                "image_height": HEIGHT,
                "fx": FOCAL_PX,
                "fy": FOCAL_PX,
                "cx": (WIDTH - 1) / 2,
                "cy": (HEIGHT - 1) / 2,
                "distortion": [0, 0, 0, 0, 0],
                "rms_px": 0.0,  # 렌더링한 영상이라 보정 오차가 없다
                "views": 0,
            },
            indent=2,
        )
    )
    rows = []
    frame = 0
    with mujoco.Renderer(model, HEIGHT, WIDTH) as renderer:
        while data.time < duration:
            # 다음 프레임 시각까지 물리 진행
            next_t = frame / FPS
            while data.time < next_t:
                data.ctrl[:] = np.radians(target_at(segments, data.time))
                mujoco.mj_step(model, data)
            x, y, _ = ball_pos_board_m(data)
            if (
                not fallen
                and np.hypot(x - exit_xy[0], y - exit_xy[1]) < maze.exit_radius_m
            ):
                fallen = True  # 실물에서는 구멍으로 떨어져 보이지 않는다
                model.geom_rgba[ball_geom, 3] = 0.0
            renderer.update_scene(data, camera="top")
            Image.fromarray(renderer.render()).save(out / f"frame_{frame:04d}.png")
            pitch, roll = np.degrees(
                data.qpos[
                    [
                        model.joint("gimbal_pitch").qposadr[0],
                        model.joint("gimbal_roll").qposadr[0],
                    ]
                ]
            )
            rows.append(
                [
                    frame,
                    f"{data.time:.4f}",
                    f"{x:.5f}",
                    f"{y:.5f}",
                    int(not fallen),
                    f"{pitch:.3f}",
                    f"{roll:.3f}",
                ]
            )
            frame += 1
    with open(out / "truth.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["frame", "t", "x_m", "y_m", "visible", "pitch_deg", "roll_deg"]
        )
        writer.writerows(rows)
    print(
        f"{name}: 프레임 {frame}개, {duration:.1f} s, 출구 도달 {'예' if fallen else '아니오'} → {out}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenario", choices=[*SCENARIOS, "all"], default="all")
    args = parser.parse_args()
    for name in SCENARIOS if args.scenario == "all" else [args.scenario]:
        run(name, args.out / name)


if __name__ == "__main__":
    main()
