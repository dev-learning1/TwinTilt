import { TILT_LIMIT_DEG, TILT_WARN_DEG } from '../../domain/constants';
import type { Tone } from '../../domain/types';
import { clamp, signed } from '../../format';

const CX = 75;
const CY = 80;
const RADIUS = 60;
const SCALE_DEG = 20;
const SCREEN_PER_TILT = 4.5; // 기울기 ±20°를 화면의 ±90°로

function point(deg: number, radius = RADIUS) {
  const angle = (deg * SCREEN_PER_TILT * Math.PI) / 180;
  return [(CX + radius * Math.sin(angle)).toFixed(1), (CY - radius * Math.cos(angle)).toFixed(1)];
}

const arc = (from: number, to: number) =>
  `M ${point(from).join(' ')} A ${RADIUS} ${RADIUS} 0 0 1 ${point(to).join(' ')}`;

function LimitTick({ deg }: { deg: number }) {
  const [x1, y1] = point(deg, RADIUS - 9);
  const [x2, y2] = point(deg, RADIUS + 9);
  return <line x1={x1} y1={y1} x2={x2} y2={y2} className="tick" />;
}

/** 반원 게이지 하나 (pitch 또는 roll). */
export function TiltGauge({ label, tone, deg }: { label: string; tone: Tone; deg: number }) {
  const shown = clamp(deg, -SCALE_DEG, SCALE_DEG);
  const [low, high] = [Math.min(0, shown), Math.max(0, shown)];
  const size = Math.abs(deg);
  const status = size >= TILT_LIMIT_DEG ? '한계 초과' : size >= TILT_WARN_DEG ? '한계 근접' : '정상';
  return (
    <div className="gauge">
      <svg viewBox="0 0 150 96" role="img" aria-label={`${label} ${signed(deg)}도`}>
        <path d={arc(-TILT_LIMIT_DEG, TILT_LIMIT_DEG)} className="band track" fill="none" />
        <path d={arc(-SCALE_DEG, -TILT_LIMIT_DEG)} className="band danger" fill="none" />
        <path d={arc(TILT_LIMIT_DEG, SCALE_DEG)} className="band danger" fill="none" />
        <path d={high - low < 0.05 ? `M ${CX} 20` : arc(low, high)} className={`band stroke-${tone}`} fill="none" />
        <LimitTick deg={-TILT_LIMIT_DEG} />
        <LimitTick deg={TILT_LIMIT_DEG} />
        <line x1={CX} y1={12} x2={CX} y2={24} className="zero" />
        <line x1={CX} y1={CY} x2={CX} y2={30} className="needle" transform={`rotate(${shown * SCREEN_PER_TILT} ${CX} ${CY})`} />
        <circle cx={CX} cy={CY} r={5} className="fill-ink" />
      </svg>
      <span className={`mono gauge-value ${tone}`}>{signed(deg)}°</span>
      <span className="muted small">
        {label} · <span className={size >= TILT_WARN_DEG ? 'error' : 'soft'}>{status}</span>
      </span>
    </div>
  );
}
