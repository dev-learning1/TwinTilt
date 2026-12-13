import { BOARD_PX, PX_TO_MM } from '../../domain/constants';
import type { OrbitCamera } from '../../domain/OrbitCamera';
import type { Point, TwinFrame } from '../../domain/types';
import { Extrude } from './Extrude';

/** [left, top, width, height] (px) */
const WALLS = [
  [0, 0, 440, 10], [0, 430, 440, 10], [0, 0, 10, 440], [430, 0, 10, 440],
  [100, 10, 8, 160], [100, 170, 160, 8], [180, 250, 8, 180], [10, 250, 110, 8],
  [260, 330, 170, 8], [330, 90, 8, 240], [180, 90, 150, 8], [260, 170, 8, 80],
];
const BALL_PX = 22;

/** 판 좌표(mm)에 있는 지름 22px 원의 left/top. */
function place({ x, y }: Point, dx = 0, dy = 0) {
  const corner = BOARD_PX / 2 - BALL_PX / 2;
  return { left: corner + x / PX_TO_MM + dx, top: corner - y / PX_TO_MM + dy };
}

/** 기울어지는 미로판과 그 위의 공. */
export function BoardView({ frame, camera, shadow }: { frame: TwinFrame; camera: OrbitCamera; shadow: boolean }) {
  const facing = `translateZ(11px) ${camera.billboardTransform(frame)}`;
  return (
    <div className="g3d abs board" style={{ transform: `rotateY(${frame.pitch}deg) rotateX(${frame.roll}deg)` }}>
      {[-34, 440].map((left) => (
        <Extrude key={left} kind="handle" box={{ left, top: 196, width: 34, height: 48 }} heights={[0, 4, 8]} />
      ))}
      <div className="abs exit" />
      <span className="abs exit-label">출구</span>
      <span className="abs axis-label" style={{ left: 404, top: 212 }}>+X</span>
      <span className="abs axis-label" style={{ left: 212, top: 14 }}>+Y</span>
      {WALLS.map(([left, top, width, height], i) => (
        <Extrude key={i} kind="wall" box={{ left, top, width, height }} heights={[0, 7, 14]} />
      ))}
      {shadow && <div className="abs ball ghost" style={{ ...place(frame.simBall), transform: facing }} />}
      <div className="abs ball drop" style={place(frame.ball, 1, 3)} />
      <div className="abs ball real" style={{ ...place(frame.ball), transform: facing }} />
    </div>
  );
}
