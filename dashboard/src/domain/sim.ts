import { EMPTY_STATE, type MujocoState } from './mujoco';

/** 시작 버튼 하나. 정책을 불러왔으면 run, 못 불러왔으면 error가 있다. */
export interface SimPolicy {
  run?: string;
  error?: string;
}

/** /api/mujoco/state가 주는 형식 (scripts/mujoco_bridge.py의 PolicySource). */
export interface SimState extends MujocoState {
  play: {
    /** 마지막으로 시작한 정책. 아직 시작하지 않았으면 null */
    algo: string | null;
    running: boolean;
    /** 마지막으로 끝난 판의 시간 [s] */
    lastSec: number | null;
    /** 정책 행동에 곱한 크기 */
    actionScale: number | null;
    /** 알고리즘 → 정책 */
    policies: Record<string, SimPolicy>;
  };
}

export const EMPTY_SIM: SimState = {
  ...EMPTY_STATE,
  play: { algo: null, running: false, lastSec: null, actionScale: null, policies: {} },
};
