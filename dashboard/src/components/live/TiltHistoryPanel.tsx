import { HISTORY_WINDOW_S, TILT_LIMIT_DEG } from '../../domain/constants';
import type { Tilt } from '../../domain/types';
import { Legend } from '../Legend';
import { LineChart } from '../LineChart';
import { Panel } from '../Panel';

export function TiltHistoryPanel({ history, current = true }: { history: Tilt[]; /** 끝이 지금 값인지. 신호가 끊겼으면 false */ current?: boolean }) {
  const series = (axis: keyof Tilt, kind: string) => ({
    key: axis,
    kind,
    points: history.map((sample, i): [number, number] =>
      [-HISTORY_WINDOW_S + (i * HISTORY_WINDOW_S) / (history.length - 1), sample[axis]]),
  });
  return (
    <Panel
      title="최근 10초"
      aside={
        <div className="legends muted small">
          <Legend marker="line-key accent">pitch</Legend>
          <Legend marker="line-key violet">roll</Legend>
        </div>
      }
    >
      <LineChart
        label="최근 10초 pitch와 roll 그래프"
        size={[320, 134]}
        plot={{ x0: 30, x1: 314, y0: 118, y1: 8 }}
        x={[-HISTORY_WINDOW_S, 0]}
        y={[-20, 20]}
        yTicks={[
          { value: TILT_LIMIT_DEG, label: `+${TILT_LIMIT_DEG}`, kind: 'limit' },
          { value: 0, label: '0' },
          { value: -TILT_LIMIT_DEG, label: `−${TILT_LIMIT_DEG}`, kind: 'limit' },
        ]}
        xTicks={[{ value: -HISTORY_WINDOW_S, label: '−10 s' }, { value: -5, label: '−5 s' }, { value: 0, label: current ? '지금' : '끊김' }]}
        series={[series('roll', 'violet'), series('pitch', 'accent')]}
      />
    </Panel>
  );
}
