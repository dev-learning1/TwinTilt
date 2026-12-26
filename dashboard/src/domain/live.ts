import { EMPTY_STATE, type MujocoState } from './mujoco';
import type { Side } from './types';

export interface GripperState {
  /** 열린 정도 [%]. 100이 완전히 열림 */
  pct: number;
  /** 물체를 물었는지 */
  held: boolean;
}

/** /api/live/state가 주는 형식 (scripts/mujoco_bridge.py의 LiveSource). */
export interface LiveState extends MujocoState {
  live: {
    /** 로봇 쪽 프로그램의 신호가 지금 들어오는지 */
    connected: boolean;
    /** 두 팔의 관절각이 들어오는지 */
    arms: boolean;
    /** 두 그리퍼가 판을 물고 있는지 */
    held: boolean;
    /** 팔 신호가 없으면 null */
    grippers: Record<Side, GripperState> | null;
    ballSeen: boolean;
    /** 실제 카메라 화면이 들어오는지 */
    camera: boolean;
    tiltFrom: 'imu' | 'joints';
    /** 정책이 미로를 푸는 중인지 */
    running: boolean;
    /** 형식이 다른 신호를 받았을 때의 설명 */
    error: string | null;
  };
}

export const EMPTY_LIVE: LiveState = {
  ...EMPTY_STATE,
  live: { connected: false, arms: false, held: false, grippers: null, ballSeen: false, camera: false, tiltFrom: 'joints', running: false, error: null },
};
