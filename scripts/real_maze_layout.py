"""실측 간격으로 실제 미로(configs/mazes/real.yaml)의 벽 좌표를 계산한다.

측정값은 벽 면 사이의 빈 간격(cm)이다(2026.12.10 실측, docs/maze_board_coords.png).
벽 좌표는 벽 두께의 가운데 선이다. 모델은 벽 끝을 두께의 절반만큼 늘리므로
자유 끝의 끝점 = 끝 면 - T/2 이다. 계산은 cm로 하고 yaml에는 m로 쓴다.

사용:
    python scripts/real_maze_layout.py                  # 벽 좌표, 좁은 틈, 입구→출구 연결 확인
    python scripts/real_maze_layout.py --write          # real.yaml의 walls_m 좌표와 start_m을 갱신 (주석 유지)
    python scripts/real_maze_layout.py --drawing docs/maze_drawing.png   # 실측 도면 그리기

실측값을 다시 재면 아래 "실측 간격" 부분만 고치고 --write, --drawing을 다시 돌린다.
"""

import argparse
import itertools
import math
import re
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REAL_YAML = ROOT / "configs" / "mazes" / "real.yaml"

# ── 실측 간격 (cm) ────────────────────────────────────────────────
T = 0.3  # 벽 두께
h = T / 2
HXc, HYc = 15.0, 14.65  # 판 안쪽 30.0 × 29.3의 절반

# 세로 위치 (위 외벽 안쪽 면 y = 14.65에서 아래로)
y9 = HYc - 4.5 - h  # 9 가로
y19 = y9 - h - 5.3 - h  # 19 가로
y5l_top = HYc - 5.5 - h  # 5 세로 왼쪽의 위 끝 (끝 면이 위 외벽에서 5.5)


def y10u_at(x):
    """10 가로 위 (기울어짐): "19 가로"까지 x=-7.8에서 4.3, x=-0.7에서 4.1."""
    y_a = y19 - h - 4.3 - h
    y_b = y19 - h - 4.1 - h
    return y_a + (y_b - y_a) * (x + 7.8) / (-0.7 + 7.8)


y4l = y10u_at(-6.6) - h - 4.1 - h  # 4 가로 왼쪽 (x=-6.6에서 "10 가로 위"와 4.1)
y15m = y4l - h - 4.1 - h  # 15 가로의 x=-11.5 지점 ("4 가로 왼쪽"과 4.1)
y15r = -HYc + 5.3 + h  # 15 가로 오른쪽 끝 (출구 통로 입구, 아래 외벽까지 5.3)
yrim = (
    y19 - h - 4.4 - h
)  # 4 가로 오른쪽 ("19 가로"에서 4.4. 위 외벽 기준 14.6과는 2 mm 차이)
y4d = -HYc + 6.4 + h  # 4 가로 아래 (아래 외벽에서 6.4)
y10d = y4d + h + 4.05 + h  # 10 가로 아래 ("4 가로 아래"와 실측 4.0, 공 통로라 4.05)
y5m_bot = y10d + h + 4.05 + h  # 5 세로 가운데 아래 끝 ("10 가로 아래"와 4.05)

# 가로 위치 (왼쪽 외벽 안쪽 면 x = -15에서 오른쪽으로)
x5l = -HXc + 5.4 + h  # 5 세로 왼쪽
x5u = x5l + h + 4.3 + h  # 5 세로 위


def x10r_at(y):
    """10 세로 오른쪽 (기울어짐): 오른쪽 외벽까지 y=13.6에서 5.9, y=6.0에서 5.7."""
    x_a = HXc - 5.9 - h
    x_b = HXc - 5.7 - h
    return x_a + (x_b - x_a) * (y - 13.6) / (6.0 - 13.6)


x10rT, x10rB = x10r_at(HYc), x10r_at(y19)  # 10 세로 오른쪽 위 끝, 아래 끝
x9e = x10r_at(y9) - h - 4.5 - h  # 9 가로 오른쪽 끝 ("10 세로 오른쪽"과 4.5)
x43 = -HXc + 4.9 + h  # 4.3 세로
x4r = HXc - 4.2 - h  # 4 세로 오른쪽 (오른쪽 외벽까지 4.2)
x5m = x4r - h - 5.3 - h  # 5 세로 가운데 ("4 세로 오른쪽"까지 5.3)
x4m = x5m - h - 4.5 - h  # 4 세로 가운데 ("5 세로 가운데"까지 4.5)
x4le = x4m - h - 6.2 - h  # 4 가로 왼쪽의 오른쪽 끝
x4de = HXc - 4.5 - h  # 4 가로 아래 오른쪽 끝
x4d = x4de - 4.0  # 4 세로 아래 (4 가로 아래 길이 4)
x15e = x4d - h - 6.3 - h  # 15 가로 오른쪽 끝
# 15 가로 (기울어짐): x=-11.5 점과 오른쪽 끝 점을 잇는 직선을 왼쪽 외벽까지 늘린다
y15 = y15m + (y15m - y15r) * (HXc - 11.5) / (x15e + 11.5)


def c(*v):
    return [round(a / 100, 4) for a in v]


# 이름은 docs/maze_board.jpg의 길이 라벨, 순서는 real.yaml과 같다
WALLS = [
    ("5 세로 위", c(x5u, HYc, x5u, y9)),
    ("9 가로", c(x5u, y9, x9e, y9)),
    ("10 세로 오른쪽", c(x10rT, HYc, x10rB, y19)),
    ("19 가로", c(x5l, y19, x10rB, y19)),
    ("5 세로 왼쪽", c(x5l, y19, x5l, y5l_top)),
    ("5 세로 가운데", c(x5m, y19, x5m, y5m_bot)),
    ("10 가로 위", c(x43, y10u_at(x43), x4m, y10u_at(x4m))),
    ("4.3 세로", c(x43, y10u_at(x43), x43, y4l)),
    ("4 가로 왼쪽", c(x43, y4l, x4le, y4l)),
    ("4 세로 가운데", c(x4m, y10u_at(x4m), x4m, y10d)),
    ("10 가로 아래", c(x4m, y10d, x4r, y10d)),
    ("4 세로 오른쪽", c(x4r, y10d, x4r, yrim)),
    ("4 가로 오른쪽", c(x4r, yrim, HXc, yrim)),
    ("4 세로 아래", c(x4d, y10d, x4d, y4d)),
    ("4 가로 아래", c(x4d, y4d, x4de, y4d)),
    ("15 가로", c(-HXc, y15, x15e, y15r)),
]
START = c((x10r_at(11.0) + h + HXc) / 2, 11.0)  # 입구 통로 가운데. y는 추정
EXIT = c(-12.4, -11.25)  # real.yaml exit_m과 같다
BALL_R = 0.020


# ── 확인 ──────────────────────────────────────────────────────────
def _point_seg_dist(p, s):
    x1, y1, x2, y2 = s
    dx, dy = x2 - x1, y2 - y1
    t = max(0.0, min(1.0, ((p[0] - x1) * dx + (p[1] - y1) * dy) / (dx * dx + dy * dy)))
    return math.dist(p, (x1 + t * dx, y1 + t * dy))


def _seg_seg_dist(a, b):
    return min(
        _point_seg_dist(a[:2], b),
        _point_seg_dist(a[2:], b),
        _point_seg_dist(b[:2], a),
        _point_seg_dist(b[2:], a),
    )


def report_gaps():
    """5 cm보다 좁은 벽 사이 틈을 출력한다. 서로 붙은 벽의 모서리끼리도 나오므로 통로인지는 눈으로 본다."""
    hx, hy, t = HXc / 100, HYc / 100, T / 100
    outer = [
        ("외벽 위", [-hx - t / 2, hy + t / 2, hx + t / 2, hy + t / 2]),
        ("외벽 아래", [-hx - t / 2, -hy - t / 2, hx + t / 2, -hy - t / 2]),
        ("외벽 왼쪽", [-hx - t / 2, -hy, -hx - t / 2, hy]),
        ("외벽 오른쪽", [hx + t / 2, -hy, hx + t / 2, hy]),
    ]
    for (n1, s1), (n2, s2) in itertools.combinations(WALLS + outer, 2):
        gap = _seg_seg_dist(s1, s2) - t
        if 1e-6 < gap < 0.05:
            print(f"  틈 {gap * 100:5.2f} cm  {n1} ↔ {n2}")


def exit_reachable(grid_m=0.0005):
    """벽을 (T/2 + 공 반지름)만큼 부풀린 격자에서 입구 → 출구가 이어지는지 BFS로 본다."""
    import numpy as np

    hx, hy = HXc / 100, HYc / 100
    nx, ny = round(2 * hx / grid_m), round(2 * hy / grid_m)
    xs = -hx + grid_m / 2 + np.arange(nx) * grid_m
    ys = -hy + grid_m / 2 + np.arange(ny) * grid_m
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    free = (abs(X) <= hx - BALL_R) & (abs(Y) <= hy - BALL_R)
    for _, (x1, y1, x2, y2) in WALLS:
        dx, dy = x2 - x1, y2 - y1
        t = np.clip(((X - x1) * dx + (Y - y1) * dy) / (dx * dx + dy * dy), 0, 1)
        free &= np.hypot(X - (x1 + t * dx), Y - (y1 + t * dy)) > T / 200 + BALL_R

    def cell(p):
        return int((p[0] + hx) / grid_m), int((p[1] + hy) / grid_m)

    s, e = cell(START), cell(EXIT)
    if not (free[s] and free[e]):
        return False
    seen = np.zeros_like(free)
    seen[s] = True
    q = deque([s])
    while q:
        i, j = q.popleft()
        for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if 0 <= a < nx and 0 <= b < ny and free[a, b] and not seen[a, b]:
                seen[a, b] = True
                q.append((a, b))
    return bool(seen[e])


# ── real.yaml 갱신 ───────────────────────────────────────────────
def write_yaml(path=REAL_YAML):
    """walls_m 각 줄의 좌표와 start_m만 바꾼다. 줄 끝 주석의 벽 이름으로 짝을 찾는다."""
    text = path.read_text(encoding="utf-8")
    coords = dict(WALLS)

    def wall_line(m):
        name = m.group(1).split(" (")[0].strip()
        v = ", ".join(f"{a:7.4f}" for a in coords[name])
        return f"  - [{v}]   # {m.group(1)}"

    text, n = re.subn(r"^  - \[[^\]]*\]   # (.*)$", wall_line, text, flags=re.MULTILINE)
    if n != len(WALLS):
        raise SystemExit(f"walls_m 줄 {n}개를 찾았다 ({len(WALLS)}개여야 한다)")
    text = re.sub(
        r"^start_m: \[[^\]]*\]",
        f"start_m: [{START[0]}, {START[1]:.3f}]",
        text,
        count=1,
        flags=re.MULTILINE,
    )
    path.write_text(text, encoding="utf-8")
    print(f"{path.relative_to(ROOT)} 갱신: 벽 {n}개, start_m {START}")


# ── 도면 ─────────────────────────────────────────────────────────
FONT_DIRS = [
    "/usr/share/fonts/truetype/nanum",
    "/usr/share/fonts/nanum",
    "C:/Windows/Fonts",
]


def _font(bold, size):
    from PIL import ImageFont

    names = ["NanumSquareB.ttf", "NanumGothicBold.ttf", "malgunbd.ttf"]
    if not bold:
        names = ["NanumSquareR.ttf", "NanumGothic.ttf", "malgun.ttf"]
    for d in FONT_DIRS:
        for n in names:
            if Path(d, n).exists():
                return ImageFont.truetype(str(Path(d, n)), size)
    raise SystemExit("한글 글꼴(나눔 또는 맑은 고딕)을 찾지 못했다. FONT_DIRS를 고친다")


def draw(out):
    """사진 없이 선으로 그린 실측 도면. 파란 치수 = 실측 그대로, 빨간 치수 = 모델 값(괄호 안 실측)."""
    from PIL import Image, ImageDraw

    K = 30  # px / cm
    OX, OY = HXc + T, HYc + T  # 외벽 바깥 반폭
    HS = 3.7  # 손잡이 한 변
    ML, MT = 130 + HS * K, 110  # 왼쪽·위 여백
    Wpx, Hpx = int(2 * ML + 2 * OX * K), int(MT + 2 * OY * K + 300)
    im = Image.new("RGB", (Wpx, Hpx), "white")
    d = ImageDraw.Draw(im)

    def FB(s):
        return _font(True, s)

    def FR(s):
        return _font(False, s)

    def P(x, y):  # 판 좌표(cm) → px
        return ML + (x + OX) * K, MT + (OY - y) * K

    def rect(x0, y0, x1, y1, **kw):
        d.rectangle([P(min(x0, x1), max(y0, y1)), P(max(x0, x1), min(y0, y1))], **kw)

    def arrow_heads(a, b, col, size):
        for p, q in ((a, b), (b, a)):
            ang = math.atan2(q[1] - p[1], q[0] - p[0])
            for s in (0.45, -0.45):
                tip = (p[0] + size * math.cos(ang + s), p[1] + size * math.sin(ang + s))
                d.line([p, tip], fill=col, width=2)

    # 5 cm 격자
    for k in range(-3, 4):
        d.line([P(k * 5, -HYc), P(k * 5, HYc)], fill=(232, 236, 245))
    for k in range(-2, 3):
        d.line([P(-HXc, k * 5), P(HXc, k * 5)], fill=(232, 236, 245))
    # 손잡이
    for s in (-1, 1):
        cx = s * (OX + HS / 2)
        fill = (255, 236, 214) if s < 0 else (214, 245, 238)
        rect(
            cx - HS / 2,
            -HS / 2,
            cx + HS / 2,
            HS / 2,
            fill=fill,
            outline=(120, 120, 120),
            width=2,
        )
        f = FR(15)
        for t, y in (
            ("arm_l 손잡이" if s < 0 else "arm_r 손잡이", P(cx, -HS / 2)[1] + 6),
            ("3.7×3.7", P(cx, 0)[1] - 9),
        ):
            d.text(
                (P(cx, 0)[0] - d.textlength(t, font=f) / 2, y),
                t,
                font=f,
                fill=(90, 90, 90),
            )
    # 외벽, 내벽 (모델처럼 양 끝을 h만큼 늘린 사각형)
    rect(-OX, -OY, OX, OY, outline=(0, 0, 0), width=int(T * K))
    for _, seg in WALLS:
        x1, y1, x2, y2 = (v * 100 for v in seg)
        L = math.hypot(x2 - x1, y2 - y1)
        ux, uy = (x2 - x1) / L * h, (y2 - y1) / L * h
        corners = [
            P(x1 - ux - uy, y1 - uy + ux),
            P(x2 + ux - uy, y2 + uy + ux),
            P(x2 + ux + uy, y2 + uy - ux),
            P(x1 - ux + uy, y1 - uy - ux),
        ]
        d.polygon(corners, fill=(40, 40, 40))
    # 입구·출구
    sx, sy = START[0] * 100, START[1] * 100
    ex, ey = EXIT[0] * 100, EXIT[1] * 100
    d.ellipse(
        [P(sx - 2, sy + 2), P(sx + 2, sy - 2)],
        fill=(255, 170, 60),
        outline=(200, 110, 0),
        width=2,
    )
    d.ellipse(
        [P(ex - 2.1, ey + 2.1), P(ex + 2.1, ey - 2.1)],
        fill=(225, 225, 225),
        outline=(60, 60, 60),
        width=3,
    )
    d.text((P(sx, sy)[0] - 16, P(sx, sy)[1] - 9), "입구", font=FB(16), fill=(90, 40, 0))
    d.text(
        (P(ex, ey)[0] - 16, P(ex, ey)[1] - 9), "출구", font=FB(16), fill=(40, 40, 40)
    )
    # 원점·축
    o = P(0, 0)
    d.ellipse([o[0] - 4, o[1] - 4, o[0] + 4, o[1] + 4], fill=(200, 0, 0))
    d.line([o, P(2.5, 0)], fill=(200, 0, 0), width=2)
    d.text((P(2.6, 0)[0], o[1] - 9), "+X", font=FB(14), fill=(200, 0, 0))
    d.line([o, P(0, 2.5)], fill=(0, 140, 0), width=2)
    d.text((o[0] - 8, P(0, 2.6)[1] - 16), "+Y", font=FB(14), fill=(0, 140, 0))

    BLUE, RED = (25, 90, 200), (210, 60, 20)

    def dim(axis, at, v0, v1, meas=None, side=1, note=None):
        """axis "y": x=at에서 y가 v0~v1. axis "x": y=at에서 x가 v0~v1. 모델 값이 실측과 다르면 빨간색."""
        val = abs(v1 - v0)
        a, b = (P(at, v0), P(at, v1)) if axis == "y" else (P(v0, at), P(v1, at))
        col = BLUE if (meas is None or abs(val - meas) < 0.05) and note is None else RED
        d.line([a, b], fill=col, width=2)
        arrow_heads(a, b, col, 11)
        if abs(val * 10 - round(val * 10)) < 0.05:
            t = f"{val:.1f}".rstrip("0").rstrip(".")
        else:
            t = f"{val:.2f}"
        if col == RED:
            t += f" (실측 {note or meas})"
        f = FB(16)
        w = d.textlength(t, font=f)
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        if axis == "y":
            pos = (m[0] + 6, m[1] - 9) if side > 0 else (m[0] - w - 6, m[1] - 9)
        else:
            pos = (m[0] - w / 2, m[1] - 21 if side > 0 else m[1] + 3)
        d.rectangle([pos[0] - 2, pos[1] - 1, pos[0] + w + 2, pos[1] + 18], fill="white")
        d.text(pos, t, font=f, fill=col)

    def ext(x0, y0, x1, y1):
        """벽 끝에서 치수선까지 점선 보조선."""
        a, b = P(x0, y0), P(x1, y1)
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) / 6) or 1
        for i in range(0, n, 2):
            p = (a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n)
            q = (a[0] + (b[0] - a[0]) * (i + 1) / n, a[1] + (b[1] - a[1]) * (i + 1) / n)
            d.line([p, q], fill=(130, 130, 130), width=1)

    w15 = dict(WALLS)["15 가로"]

    def y15_at(x):
        return (
            w15[1] + (w15[3] - w15[1]) * (x / 100 - w15[0]) / (w15[2] - w15[0])
        ) * 100

    # 세로 간격
    dim("y", -2.0, HYc, y9 + h, 4.5)
    dim("y", 1.0, y9 - h, y19 + h, 5.3)
    dim("y", x5l, HYc, y5l_top + h, 5.5, side=-1)
    dim("y", 14.0, HYc, yrim + h, 14.6, side=-1, note="14.6")
    ext(x10rB + h, y19 - h, 12.6, y19 - h)
    dim("y", 12.3, y19 - h, yrim + h, 4.4, side=-1)
    dim("y", -7.8, y19 - h, y10u_at(-7.8) + h, 4.3)
    dim("y", -0.7, y19 - h, y10u_at(-0.7) + h, 4.1, side=-1)
    dim("y", -6.6, y10u_at(-6.6) - h, y4l + h, 4.1)
    dim("y", -11.5, y4l - h, y15_at(-11.5) + h, 4.1)
    dim("y", x15e, y15_at(x15e) - h, -HYc, 5.3, side=-1)
    left_gap = y15_at(-HXc) - h + HYc
    d.text(
        P(-9.6, -12.4),
        f"← 안쪽으로 갈수록 넓어짐 (왼쪽 끝 {left_gap:.1f})",
        font=FR(15),
        fill=BLUE,
    )
    dim("y", x5m, y5m_bot - h, y10d + h, 4.05, side=-1)
    dim("y", 9.0, y10d - h, y4d + h, 4.0, note="4.0")
    dim("y", 8.5, y4d - h, -HYc, 6.4)
    # 가로 간격
    dim("x", 7.0, -HXc, x5l - h, 5.4)
    ext(x5u - h, y9 - h, x5u - h, 8.6)
    dim("x", 8.8, x5l + h, x5u - h, 4.3)
    dim("x", y9, x9e + h, x10r_at(y9) - h, 4.5)
    dim("x", 13.6, x10r_at(13.6) + h, HXc, 5.9)
    dim("x", 6.0, x10r_at(6.0) + h, HXc, 5.7)
    dim("x", -2.2, -HXc, x43 - h, 4.9)
    ext(x4le + h, y4l, x4le + h, -4.0)
    ext(x4m - h, y10d - h, x4m - h, -4.2)
    dim("x", -4.0, x4le + h, x4m - h, 6.2, side=-1)
    ext(x4m + h, y10u_at(x4m) - h, x4m + h, 1.2)
    dim("x", 1.0, x4m + h, x5m - h, 4.5)
    ext(x5m + h, y5m_bot - h, x5m + h, -1.8)
    dim("x", -1.6, x5m + h, x4r - h, 5.3, side=-1)
    dim("x", -2.6, x4r + h, HXc, 4.2, side=-1)
    dim("x", y4d, x4de + h, HXc, 4.5)
    ext(x15e + h, y15r + h, x15e + h, -8.3)
    ext(x4d - h, y4d - h, x4d - h, -8.7)
    dim("x", -8.5, x15e + h, x4d - h, 6.3, side=-1)

    # 전체 치수 (판 밖)
    def outer_dim(axis, v0, v1, off, label):
        if axis == "x":
            a, b = P(v0, OY), P(v1, OY)
            a, b = (a[0], a[1] - off), (b[0], b[1] - off)
        else:
            a, b = P(-OX, v0), P(-OX, v1)
            a, b = (a[0] - off, a[1]), (b[0] - off, b[1])
        d.line([a, b], fill=(0, 0, 0), width=2)
        arrow_heads(a, b, (0, 0, 0), 12)
        f = FB(18)
        w = d.textlength(label, font=f)
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        if axis == "x":
            d.text((m[0] - w / 2, m[1] - 26), label, font=f, fill=(0, 0, 0))
        else:
            t = Image.new("RGBA", (int(w) + 4, 24), (255, 255, 255, 0))
            ImageDraw.Draw(t).text((2, 0), label, font=f, fill=(0, 0, 0))
            t = t.rotate(90, expand=True)
            im.paste(t, (int(m[0] - 28), int(m[1] - t.height / 2)), t)

    outer_dim("x", -HXc, HXc, 22, f"안쪽 {2 * HXc:.1f}")
    outer_dim("x", -OX, OX, 60, f"외벽 바깥 {2 * OX:.1f}")
    outer_dim("y", -HYc, HYc, 22 + HS * K, f"안쪽 {2 * HYc:.1f}")
    outer_dim("y", -OY, OY, 60 + HS * K, f"외벽 바깥 {2 * OY:.1f}")

    # 설명
    y0 = int(MT + 2 * OY * K + 30)
    ink, note_ink = (0, 0, 0), (180, 50, 10)
    lines = [
        ("미로판 실측 도면 (위에서 본 모습, 단위 cm, 축척 1 cm = 30 px)", FB(19), ink),
        (
            "벽 두께 0.3 · 외벽 높이 5.0 · 내벽 높이 3.5 · 손잡이 3.7×3.7, 높이 1.0 · 탁구공 지름 4.0 · 출구 구멍 지름 4.2",
            FR(16),
            ink,
        ),
        (
            "파란 치수 = 벽 면 사이 빈 간격(실측 그대로).  빨간 치수 = 모델에 넣은 값, 괄호는 실측값. 실측과 다른 이유:",
            FR(16),
            ink,
        ),
        (
            "  · 14.8: 「4 가로 오른쪽」은 「19 가로」에서 잰 4.4를 따름",
            FR(15),
            note_ink,
        ),
        ("  · 4.05: 4.0으로 쟀지만 공(4.0)이 지나가므로 여유 0.5 mm", FR(15), note_ink),
        (
            (
                "원점 = 판 안쪽 바닥 중심 (빨간 점), +X = 오른쪽 손잡이, +Y = 위쪽 변.  "
                f"입구 ({sx:.1f}, {sy:.1f}), 출구 ({ex:.1f}, {ey:.2f})"
            ),
            FR(16),
            ink,
        ),
        (
            "좌표 원본: configs/mazes/real.yaml (2026.12.10 실측), 그린 도구: scripts/real_maze_layout.py",
            FR(16),
            (90, 90, 90),
        ),
    ]
    for i, (t, f, col) in enumerate(lines):
        d.text((30, y0 + i * 30), t, font=f, fill=col)
    im = im.crop((0, 0, Wpx, y0 + len(lines) * 30 + 20))
    im.save(out)
    print(f"{out} 저장 {im.size}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--write", action="store_true", help="real.yaml의 walls_m 좌표와 start_m 갱신"
    )
    ap.add_argument("--drawing", metavar="PNG", help="실측 도면을 그려 저장")
    args = ap.parse_args()

    for name, seg in WALLS:
        length = math.dist(seg[:2], seg[2:]) * 100
        print(f"  {name:10s} {seg}  {length:5.2f} cm")
    total = sum(math.dist(s[:2], s[2:]) for _, s in WALLS)
    print(f"벽 {len(WALLS)}개, 길이 합계 {total:.4f} m, 입구 {START}, 출구 {EXIT}")
    report_gaps()
    print("입구 → 출구 연결 (0.5 mm 격자):", exit_reachable())
    if args.write:
        write_yaml()
    if args.drawing:
        draw(args.drawing)


if __name__ == "__main__":
    main()
