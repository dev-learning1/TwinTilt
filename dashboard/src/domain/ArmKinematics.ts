import type { Side, Tilt } from './types';

const RAD_TO_DEG = 180 / Math.PI;

export interface ArmPose {
  shoulder: number;
  elbow: number;
  wrist: number;
  /** 화면에 표시하는 J1~J6 (deg) */
  joints: number[];
}

/**
 * 화면용 2링크 팔. 손목이 손잡이를 따라가는 어깨·팔꿈치·손목 각을 구한다.
 * 실제 FR5 기구학이 아니라 미리보기용 근사다 (길이 단위 px).
 */
export class ArmKinematics {
  static readonly UPPER = 170;
  static readonly FORE = 150;

  constructor(private readonly side: Side) {}

  solve({ pitch, roll }: Tilt): ArmPose {
    const { UPPER, FORE } = ArmKinematics;
    const right = this.side === 'R';
    const gripHeight = (right ? -240 : 240) * Math.sin(pitch / RAD_TO_DEG) + 7;
    const dx = 140;
    const dy = 180 + gripHeight - 110;
    const reach = Math.hypot(dx, dy);
    const cos = (reach ** 2 - UPPER ** 2 - FORE ** 2) / (2 * UPPER * FORE);
    const bend = Math.acos(Math.max(-1, Math.min(1, cos)));
    const shoulder =
      (Math.atan2(dy, dx) + Math.atan2(FORE * Math.sin(bend), UPPER + FORE * Math.cos(bend))) *
      RAD_TO_DEG;
    const elbow = -bend * RAD_TO_DEG;
    const wrist = -(shoulder + elbow);
    return {
      shoulder,
      elbow,
      wrist,
      joints: [0, 90 - shoulder, -elbow, wrist, 90, right ? roll : -roll],
    };
  }
}
