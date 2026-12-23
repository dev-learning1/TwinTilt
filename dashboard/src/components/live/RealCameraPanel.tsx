import { REPLAY_URL } from '../../domain/mujoco';
import type { Point } from '../../domain/types';
import { CameraFrame } from './CameraFrame';
import { MujocoStream } from './MujocoStream';

/** 판을 기록할 때 찍은 카메라 영상. MuJoCo 화면과 같은 시각에 맞춰 나온다. */
export function RealCameraPanel({ ball, online, instance }: { ball: Point; online: boolean; instance: number }) {
  return (
    <CameraFrame
      label="실제 카메라 영상"
      title="위에서 본 판"
      aside="실제 카메라 영상"
      ball={ball}
      offline={online ? null : '연결 없음'}
    >
      <div className="real-camera">
        <MujocoStream url={REPLAY_URL} name="real" alt="위에서 찍은 실물 미로판과 두 팔" online={online} instance={instance} />
      </div>
    </CameraFrame>
  );
}
