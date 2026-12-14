import { EPISODE_LIMIT_S, TILT_LIMIT_DEG } from '../../domain/constants';
import type { TwinFrame } from '../../domain/types';
import { signed } from '../../format';
import { Panel } from '../Panel';
import { ProgressBar } from '../ProgressBar';
import { BigValue, StatGrid } from '../Values';
import { TiltGauge } from './TiltGauge';

export function TiltPanel({ frame }: { frame: TwinFrame }) {
  return (
    <Panel title="판 기울기" aside={`안전 한계 ±${TILT_LIMIT_DEG}°`}>
      <div className="grid-2">
        <TiltGauge label="Pitch" tone="accent" deg={frame.pitch} />
        <TiltGauge label="Roll" tone="violet" deg={frame.roll} />
      </div>
    </Panel>
  );
}

export function BallPanel({ frame: { ball, velocity } }: { frame: TwinFrame }) {
  return (
    <Panel title="공 위치" aside="판 좌표 · mm">
      <StatGrid
        stats={[
          { label: 'x', value: signed(ball.x), unit: 'mm', tone: 'mono' },
          { label: 'y', value: signed(ball.y), unit: 'mm', tone: 'mono' },
          { label: '속도 vx', value: signed(velocity.x), unit: 'mm/s', tone: 'mono' },
          { label: '속도 vy', value: signed(velocity.y), unit: 'mm/s', tone: 'mono' },
        ]}
      />
    </Panel>
  );
}

export function EpisodePanel({ frame }: { frame: TwinFrame }) {
  return (
    <Panel
      title="에피소드 경과"
      aside={
        <span className="mono large">
          {frame.episodeTime.toFixed(1)}
          <span className="muted"> / {EPISODE_LIMIT_S} s</span>
        </span>
      }
    >
      <ProgressBar label="에피소드 경과 시간" value={frame.episodeTime} max={EPISODE_LIMIT_S} />
    </Panel>
  );
}

export function Sim2RealPanel({ frame: { ball, simBall } }: { frame: TwinFrame }) {
  return (
    <Panel title="Sim2Real 오차" aside="shadow 모드" className="shadow">
      <BigValue value={Math.hypot(ball.x - simBall.x, ball.y - simBall.y).toFixed(1)} unit="mm" tone="violet" />
      <span className="muted small">실물 공과 같은 행동으로 돌린 시뮬레이션 공 사이의 거리</span>
    </Panel>
  );
}
