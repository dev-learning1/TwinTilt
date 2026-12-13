export interface Series {
  key: string;
  points: [number, number][];
  kind: string;
  marker?: boolean;
}

export interface Tick {
  value: number;
  label: string;
  /** 눈금선 종류 (axis, limit) */
  kind?: string;
}

interface LineChartProps {
  label: string;
  /** viewBox 크기 */
  size: [number, number];
  /** 그림 영역(px). y0이 아래 */
  plot: { x0: number; x1: number; y0: number; y1: number };
  x: [number, number];
  y: [number, number];
  xTicks: Tick[];
  yTicks: Tick[];
  series: Series[];
}

const scale = ([min, max]: [number, number], from: number, to: number) => (value: number) =>
  from + ((value - min) / (max - min)) * (to - from);

/** 눈금선, 축 글자, 꺾은선을 그리는 차트. 기울기 기록과 학습 곡선이 함께 쓴다. */
export function LineChart({ label, size, plot, x, y, xTicks, yTicks, series }: LineChartProps) {
  const toX = scale(x, plot.x0, plot.x1);
  const toY = scale(y, plot.y0, plot.y1);
  const labelY = size[1] - (size[1] - plot.y0 > 20 ? 10 : 3);
  return (
    <svg viewBox={`0 0 ${size[0]} ${size[1]}`} className="chart" role="img" aria-label={label}>
      {yTicks.map((tick) => (
        <g key={tick.label}>
          <line x1={plot.x0} x2={plot.x1} y1={toY(tick.value)} y2={toY(tick.value)} className={`gridline ${tick.kind ?? ''}`} />
          <text x={plot.x0 - 6} y={toY(tick.value) + 4} textAnchor="end">{tick.label}</text>
        </g>
      ))}
      {series.map(({ key, points, kind, marker }) => {
        const mapped = points.map(([px, py]) => [toX(px).toFixed(1), toY(py).toFixed(1)]);
        const [cx, cy] = mapped[mapped.length - 1];
        return (
          <g key={key}>
            <polyline points={mapped.map((p) => p.join(',')).join(' ')} className={`series ${kind}`} />
            {marker && <circle cx={cx} cy={cy} r={4} className={`dot ${kind}`} />}
          </g>
        );
      })}
      {xTicks.map((tick, i) => (
        <text key={tick.label} x={toX(tick.value)} y={labelY} textAnchor={i === 0 ? 'start' : i === xTicks.length - 1 ? 'end' : 'middle'}>
          {tick.label}
        </text>
      ))}
    </svg>
  );
}
