"""BoardPoseEstimator(C++) 시험용 MuJoCo 천장 카메라 영상과 정답 자세를 만든다.

core/tests/test_board_pose.cpp가 tests/data/board_pose/를 읽는다. 학습 모듈 twintilt_core에
OpenCV를 넣지 않으려고 바인딩 대신 파일로 넘긴다. 저장소 루트에서 실행:

    python tests/data/make_board_pose_data.py

마커 위치는 실행 시점의 configs/board_markers.yaml이고 결과 폴더에 복사해 둔다
(실측으로 설정이 바뀌어도 저장한 영상과 어긋나지 않게).
"""

from __future__ import annotations

import math
import shutil
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

from test_board_projection import CAMERA, board_pose  # (MUJOCO_GL도 정한다)

from twintilt.sim.maze_model import BOARD_BODY, build_spec, load_maze

OUT = ROOT / "tests" / "data" / "board_pose"
MARKERS_YAML = ROOT / "configs" / "board_markers.yaml"
WIDTH, HEIGHT = 848, 480
FOCAL_PX = 617.0  # 가로 화각 69°
CAMERA_DISTANCE_M = 0.70  # 수평인 판 바닥까지
TILTS_DEG = (-15.0, 0.0, 15.0)
MODULES = 8  # 흰 여백 1칸 + 마커 6칸 + 흰 여백 1칸


def add_marker(board, marker: dict, size_m: float) -> None:
    """마커를 칸마다 얇은 상자로 붙인다 (텍스처 좌표의 뒤집힘을 피한다)."""
    png = ROOT / "hardware" / "aruco" / f"aruco_4x4_50_id{marker['id']}.png"
    image = np.array(Image.open(png))
    step = image.shape[0] // MODULES
    cell = size_m / (MODULES - 2)
    yaw = math.radians(marker["yaw_deg"])
    c, s = math.cos(yaw), math.sin(yaw)
    x0, y0, z = marker["center_m"]
    for row in range(MODULES):
        for col in range(MODULES):
            u = (col - (MODULES - 1) / 2) * cell
            v = ((MODULES - 1) / 2 - row) * cell  # 그림의 위쪽이 +Y
            gray = float(image[row * step + step // 2, col * step + step // 2] > 127)
            board.add_geom(
                name=f"aruco{marker['id']}_{row}_{col}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[cell / 2, cell / 2, 0.0005],
                pos=[x0 + c * u - s * v, y0 + s * u + c * v, z - 0.0005],
                quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)],
                rgba=[gray, gray, gray, 1],
                contype=0,
                conaffinity=0,
                mass=0,
            )


def main() -> None:
    markers = yaml.safe_load(MARKERS_YAML.read_text(encoding="utf-8"))
    spec = build_spec(load_maze(ROOT / "configs" / "mazes" / "real.yaml"))
    for marker in markers["markers"]:
        add_marker(spec.body(BOARD_BODY), marker, markers["marker_size_m"])
    camera = spec.camera(CAMERA)
    camera.fovy = math.degrees(2 * math.atan(HEIGHT / 2 / FOCAL_PX))
    camera.pos = [0, 0, spec.body("gimbal").pos[2] + CAMERA_DISTANCE_M]
    model = spec.compile()
    data = mujoco.MjData(model)

    OUT.mkdir(exist_ok=True)
    shutil.copyfile(MARKERS_YAML, OUT / "board_markers.yaml")
    cases = []
    with mujoco.Renderer(model, HEIGHT, WIDTH) as renderer:
        for pitch in TILTS_DEG:
            for roll in TILTS_DEG:
                mujoco.mj_resetData(model, data)
                for name, deg in (("gimbal_pitch", pitch), ("gimbal_roll", roll)):
                    data.qpos[model.joint(name).qposadr[0]] = math.radians(deg)
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=CAMERA)
                name = f"pose_{len(cases)}.png"
                Image.fromarray(renderer.render()).convert("L").save(
                    OUT / name, optimize=True
                )
                pose = board_pose(data)
                cases.append(
                    {
                        "image": name,
                        "pitch_deg": pitch,
                        "roll_deg": roll,
                        "rotation": np.asarray(pose.rotation).ravel().tolist(),
                        "translation_m": np.asarray(pose.translation_m).tolist(),
                    }
                )

    truth = {
        "camera": {
            "fx": FOCAL_PX,
            "fy": FOCAL_PX,
            "cx": (WIDTH - 1) / 2,
            "cy": (HEIGHT - 1) / 2,
        },
        "cases": cases,
    }
    (OUT / "truth.yaml").write_text(
        "# make_board_pose_data.py가 만든 파일. rotation은 행 우선 3×3 (판 → OpenCV 카메라)\n"
        + yaml.safe_dump(truth, sort_keys=False, default_flow_style=None),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
