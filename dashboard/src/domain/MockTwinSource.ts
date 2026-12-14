import { EPISODE_LIMIT_S, HISTORY_WINDOW_S, PX_TO_MM } from './constants';
import type { Tilt, TwinFrame, TwinSource } from './types';

const EPISODE_START_S = 23.5;
/** 시뮬레이션 공은 실물 공보다 조금 덜 움직인다 (Sim2Real 오차 흉내). */
const SIM_GAIN = { x: 0.88, y: 0.92 };

/** 한 축의 사인파 기울기와 그에 따른 공의 움직임. */
class TiltWave {
  constructor(
    private readonly amplitude: number,
    private readonly omega: number,
    private readonly ballPx: number,
  ) {}

  tilt(t: number) {
    return this.amplitude * Math.cos(this.omega * t);
  }

  ball(t: number) {
    return (this.tilt(t) / this.amplitude) * this.ballPx * PX_TO_MM;
  }

  ballSpeed(t: number) {
    return -this.ballPx * this.omega * Math.sin(this.omega * t) * PX_TO_MM;
  }
}

export class MockTwinSource implements TwinSource {
  private readonly pitch = new TiltWave(8, 1.1, 168);
  private readonly roll = new TiltWave(5, 0.85, 172);

  frame(t: number): TwinFrame {
    const ball = { x: this.pitch.ball(t), y: this.roll.ball(t) };
    return {
      t,
      ...this.tilt(t),
      ball,
      velocity: { x: this.pitch.ballSpeed(t), y: this.roll.ballSpeed(t) },
      simBall: { x: ball.x * SIM_GAIN.x, y: ball.y * SIM_GAIN.y },
      episodeTime: (EPISODE_START_S + t) % EPISODE_LIMIT_S,
    };
  }

  tiltHistory(t: number, samples = 61): Tilt[] {
    return Array.from({ length: samples }, (_, i) =>
      this.tilt(t - HISTORY_WINDOW_S + (i * HISTORY_WINDOW_S) / (samples - 1)));
  }

  private tilt(t: number): Tilt {
    return { pitch: this.pitch.tilt(t), roll: this.roll.tilt(t) };
  }
}
