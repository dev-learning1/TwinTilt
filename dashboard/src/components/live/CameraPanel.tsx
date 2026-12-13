import { CameraProjection, type Pixel } from '../../domain/CameraProjection';
import type { Point } from '../../domain/types';
import { CameraFrame } from './CameraFrame';

const EXIT_MM: Pixel[] = [[103.6, 143.2], [143.2, 143.2], [143.2, 103.6], [103.6, 103.6]];
const projection = new CameraProjection();
const BOARD_PATH = projection.outline();
const GRID_PATH = projection.grid();
const EXIT_PATH = `${projection.path(EXIT_MM)} Z`;

export function CameraPanel({ ball, online }: { ball: Point; online: boolean }) {
  const [x, y] = projection.project(ball.x, ball.y);
  return (
    <CameraFrame
      label="카메라 화면"
      title="카메라"
      aside={<span className="mono muted small">공 추적 토픽: TODO</span>}
      ball={ball}
      offline={online ? null : '신호 없음 · 마지막 프레임'}
    >
      <svg viewBox="0 0 320 186" preserveAspectRatio="xMidYMid meet" role="img" aria-label="천장 카메라 화면과 공 검출 위치">
        <path d={BOARD_PATH} className="cam-board" />
        <path d={GRID_PATH} className="cam-grid" />
        <path d={EXIT_PATH} className="cam-exit" />
        <line x1={x} x2={x} y1={4} y2={182} className="crosshair" />
        <line x1={4} x2={316} y1={y} y2={y} className="crosshair" />
        <circle cx={x} cy={y} r={5.5} className="fill-ink" />
        <rect x={x - 11} y={y - 11} width={22} height={22} className="target" />
        <text x={x - 11} y={y - 14} className="target-tag">공</text>
      </svg>
      <span className="cam-text top-left muted">천장 카메라 · 판 좌표 보정</span>
      <span className={`cam-text top-right ${online ? 'accent' : 'warn'}`}>{online ? '● 실시간 30 fps' : '정지'}</span>
    </CameraFrame>
  );
}
