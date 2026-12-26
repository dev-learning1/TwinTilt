"""화면용 두 팔 모델의 색·조명. 대시보드 테마(dashboard/styles/base.css)의 어두운 색에 맞춘다.

화면용 모델(fr5_mirror.py)에만 쓴다. 학습 환경의 모델은 바꾸지 않는다.
"""

from __future__ import annotations

import mujoco


def _rgb(code: str) -> list[float]:
    return [int(code[i : i + 2], 16) / 255 for i in (0, 2, 4)]


BACKGROUND = _rgb("24221d")  # dashboard/styles/live.css의 .viewport.mujoco와 같게
GROUND = _rgb("2a2822")
GRID_LINE = _rgb("45423a")
BOARD = _rgb("3a362f")
WALL = _rgb("8c8370")  # --stone
HANDLE = _rgb("6e6757")  # --stone-dark
BALL = _rgb("ece6d8")  # --ink
EXIT = _rgb("9aa24c")  # --accent를 조금 어둡게
ARM = _rgb("b3aa95")
FINGER = _rgb("8c8370")  # --stone
GRIPPER = _rgb("2e2b24")  # --line
FINGERTIP = _rgb("5a554a")  # 실물은 검은색이지만 배경과 구분되게 밝게
GRIPPER_BLOCK = _rgb("b4aea2")  # 실물의 은색 금속

GRID_CELL_M = 0.12


def add_theme_assets(spec: mujoco.MjSpec) -> None:
    """컴파일 전에: 단색 배경(skybox)과 바닥 격자 재질을 더한다."""
    spec.add_texture(
        name="background",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        rgb1=BACKGROUND,
        rgb2=BACKGROUND,
        width=64,
        height=384,
    )
    spec.add_texture(
        name="grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        rgb1=GROUND,
        rgb2=GROUND,
        mark=mujoco.mjtMark.mjMARK_EDGE,
        markrgb=GRID_LINE,
        width=256,
        height=256,
    )
    material = spec.add_material(
        name="grid",
        texrepeat=[1 / GRID_CELL_M, 1 / GRID_CELL_M],
        texuniform=True,
        specular=0,
        shininess=0,
        reflectance=0,
    )
    textures = list(material.textures)
    textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    material.textures = textures
    spec.geom("ground").material = "grid"


def _part_color(model: mujoco.MjModel, geom_id: int) -> list[float] | None:
    geom = model.geom(geom_id)
    name = geom.name
    body = model.body(model.geom_bodyid[geom_id]).name
    if name.endswith("_g_block"):
        return GRIPPER_BLOCK
    if name.endswith(("_lf", "_rf")):
        return FINGERTIP
    if body.startswith("arm_"):
        brightness = float(geom.rgba[:3].mean())
        if brightness > 0.8:
            return ARM
        return FINGER if brightness > 0.5 else GRIPPER
    if name.startswith("wall_"):
        return WALL
    if name.startswith("handle_"):
        return HANDLE
    if name.startswith("pedestal_"):
        return GRIPPER
    return {"board_floor": BOARD, "ball": BALL, "exit_marker": EXIT}.get(name)


def apply_theme(model: mujoco.MjModel) -> None:
    """컴파일 후에: 부품 색을 바꾸고 반사·그림자 없는 부드러운 조명으로 바꾼다."""
    for geom_id in range(model.ngeom):
        color = _part_color(model, geom_id)
        if color is not None:
            model.geom_rgba[geom_id, :3] = color
    model.site_rgba[:, 3] = 0  # 기준점 표시는 숨긴다
    model.vis.headlight.ambient[:] = 0.55
    model.vis.headlight.diffuse[:] = 0.25
    model.vis.headlight.specular[:] = 0
    model.light_diffuse[:] = 0.3
    model.light_specular[:] = 0
    model.light_castshadow[:] = 0
