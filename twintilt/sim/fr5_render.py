"""화면용 두 팔 모델을 대시보드로 보낼 JPEG 화면으로 그린다."""

from __future__ import annotations

import io

import mujoco
import numpy as np
from PIL import Image

from twintilt.sim.fr5_mirror import DualArmMirror

VIEW_SIZE = (1280, 960)
TOP_SIZE = (480, 360)
TOP_CAMERA = {"tilt": 0.0, "spin": 0.0, "zoom": 3.0}


def orbit_camera(camera: dict[str, float], pivot: np.ndarray) -> mujoco.MjvCamera:
    """대시보드의 시점 값(tilt 0 = 위에서, spin, zoom)을 MuJoCo 자유 카메라로 바꾼다."""
    view = mujoco.MjvCamera()
    view.lookat[:] = (pivot[0], pivot[1], pivot[2] + 0.05)
    view.azimuth = 90.0 + camera["spin"]
    view.elevation = -(90.0 - camera["tilt"])
    view.distance = 1.3 / max(camera["zoom"], 0.1)
    return view


def _jpeg(pixels: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, "JPEG", quality=85)
    return buffer.getvalue()


class MirrorRenderer:
    """비스듬한 화면(view)과 위에서 본 화면(top)을 그린다.

    렌더러(GL 컨텍스트)는 만든 스레드에서만 써야 한다.
    """

    def __init__(self, mirror: DualArmMirror) -> None:
        self.mirror = mirror
        self._view = mujoco.Renderer(mirror.model, VIEW_SIZE[1], VIEW_SIZE[0])
        self._top = mujoco.Renderer(mirror.model, TOP_SIZE[1], TOP_SIZE[0])
        self._top_camera = orbit_camera(TOP_CAMERA, mirror.pivot)

    def render(self, camera: dict[str, float]) -> dict[str, bytes]:
        data = self.mirror.data
        self._view.update_scene(data, orbit_camera(camera, self.mirror.pivot))
        self._top.update_scene(data, self._top_camera)
        return {"view": _jpeg(self._view.render()), "top": _jpeg(self._top.render())}
