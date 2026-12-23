import type { Point } from '../../domain/types';
import { CameraFrame } from './CameraFrame';
import { MujocoStream } from './MujocoStream';

interface MujocoCameraPanelProps {
  url: string;
  ball: Point | null;
  online: boolean;
  instance: number;
  aside?: string;
}

export function MujocoCameraPanel({ url, ball, online, instance, aside = 'MuJoCo 화면 · 실물 카메라 아님' }: MujocoCameraPanelProps) {
  return (
    <CameraFrame
      label="위에서 본 화면"
      title="위에서 본 판"
      aside={aside}
      ball={ball}
      offline={online ? null : 'MuJoCo 연결 없음'}
    >
      <MujocoStream url={url} name="top" alt="MuJoCo에서 위에서 내려다본 미로판" online={online} instance={instance} />
    </CameraFrame>
  );
}
