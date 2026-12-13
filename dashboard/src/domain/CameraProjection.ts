import { BOARD_MM } from './constants';

const HALF = BOARD_MM / 2;

export type Pixel = [number, number];

const lerp = (a: Pixel, b: Pixel, k: number): Pixel => [
  a[0] + (b[0] - a[0]) * k,
  a[1] + (b[1] - a[1]) * k,
];

/** 판 좌표(mm)를 천장 카메라 화면의 사다리꼴 위 픽셀로 옮긴다. */
export class CameraProjection {
  /** corners: 왼쪽 위, 오른쪽 위, 오른쪽 아래, 왼쪽 아래 */
  constructor(
    private readonly corners: [Pixel, Pixel, Pixel, Pixel] = [[78, 22], [242, 22], [262, 166], [58, 166]],
  ) {}

  project(x: number, y: number): Pixel {
    const [tl, tr, br, bl] = this.corners;
    const u = (x / HALF + 1) / 2;
    const v = (1 - y / HALF) / 2;
    return lerp(lerp(tl, tr, u), lerp(bl, br, u), v);
  }

  /** 판 좌표 점들을 잇는 SVG 경로 */
  path(points: Pixel[]) {
    return points
      .map(([x, y], i) => {
        const [px, py] = this.project(x, y);
        return `${i ? 'L' : 'M'} ${px.toFixed(1)} ${py.toFixed(1)}`;
      })
      .join(' ');
  }

  outline() {
    return `M ${this.corners.map((c) => c.join(' ')).join(' L ')} Z`;
  }

  grid(step = 50, limit = 100) {
    const lines: string[] = [];
    for (let k = -limit; k <= limit; k += step) {
      lines.push(this.path([[k, HALF], [k, -HALF]]), this.path([[-HALF, k], [HALF, k]]));
    }
    return lines.join(' ');
  }
}
