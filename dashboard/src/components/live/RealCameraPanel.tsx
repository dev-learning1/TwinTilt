import type { Point } from '../../domain/types';
import { CameraFrame } from './CameraFrame';
import { MujocoStream } from './MujocoStream';

interface RealCameraPanelProps {
  /** 브리지 주소 */
  url: string;
  /** 공이 안 보이면 null */
  ball: Point | null;
  online: boolean;
  instance: number;
}

/** 실제 카메라 영상. 실물 기록에서는 MuJoCo 화면과 같은 시각에 맞춰 나온다. */
export function RealCameraPanel({ url, ball, online, instance }: RealCameraPanelProps) {
  return (
    <CameraFrame
      label="실제 카메라 영상"
      title="위에서 본 판"
      aside="실제 카메라 영상"
      ball={ball}
      offline={online ? null : '연결 없음'}
    >
      <div className="real-camera">
        <MujocoStream url={url} name="real" alt="위에서 찍은 실물 미로판과 두 팔" online={online} instance={instance} />
      </div>
    </CameraFrame>
  );
}
