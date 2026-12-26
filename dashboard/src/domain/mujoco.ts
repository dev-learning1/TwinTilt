import type { Side, Tilt, TwinFrame } from './types';

export const MUJOCO_URL = 'api/mujoco';
export const REPLAY_URL = 'api/replay';
export const LIVE_URL = 'api/live';

/** /api/mujoco/state가 주는 형식 (scripts/mujoco_bridge.py). */
export interface MujocoState extends TwinFrame {
  /** 브리지를 다시 띄우면 바뀌는 값 */
  instance: number;
  joints: Record<Side, number[]>;
  history: Tilt[];
  run: string;
  stage: number;
  episodes: number;
  successes: number;
}

/** 첫 응답이 오기 전에 화면을 그리는 값. */
export const EMPTY_STATE: MujocoState = {
  instance: 0,
  t: 0,
  pitch: 0,
  roll: 0,
  ball: { x: 0, y: 0 },
  velocity: { x: 0, y: 0 },
  simBall: { x: 0, y: 0 },
  episodeTime: 0,
  joints: { L: [0, 0, 0, 0, 0, 0], R: [0, 0, 0, 0, 0, 0] },
  history: [{ pitch: 0, roll: 0 }, { pitch: 0, roll: 0 }],
  run: '',
  stage: 0,
  episodes: 0,
  successes: 0,
};
