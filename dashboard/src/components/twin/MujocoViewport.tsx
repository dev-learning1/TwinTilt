import { useEffect, type ReactNode } from 'react';
import type { MujocoState } from '../../domain/mujoco';
import { CAMERA_PRESETS, LIVE_PRESETS, type CameraKey } from '../../domain/OrbitCamera';
import { useOrbitCamera } from '../../hooks/useOrbitCamera';
import { MujocoStream } from '../live/MujocoStream';
import { ViewportFrame, type Notice } from './ViewportFrame';

interface MujocoViewportProps {
  /** 브리지 주소 */
  url: string;
  state: MujocoState;
  online: boolean;
  error: string | null;
  initialCamera: CameraKey;
  /** 그리퍼를 크게 보는 시점 버튼을 더한다 */
  gripViews?: boolean;
  /** 위 줄 오른쪽 */
  readouts: ReactNode;
  /** 아래 줄 왼쪽: 무엇을 보여 주는 화면인지 */
  note: string;
  /** 아래 줄 오른쪽: 팔 자세가 어디서 오는지 */
  armsNote: string;
  /** 브리지에 연결된 뒤에도 화면을 덮을 안내 */
  notice?: Notice | null;
}

/** MuJoCo 영상 화면. 시점 버튼·드래그·휠 값을 브리지의 카메라에 보낸다. */
export function MujocoViewport({ url, state, online, error, initialCamera, gripViews = false, readouts, note, armsNote, notice = null }: MujocoViewportProps) {
  const orbit = useOrbitCamera(initialCamera);
  const { camera } = orbit;
  const { tilt, spin, zoom, target } = camera;

  useEffect(() => {
    if (online) void fetch(`${url}/camera?tilt=${tilt}&spin=${spin}&zoom=${zoom}&target=${target}`).catch(() => {});
  }, [url, online, state.instance, tilt, spin, zoom, target]);

  return (
    <ViewportFrame
      label="MuJoCo 화면"
      className="mujoco"
      orbit={orbit}
      cameras={gripViews ? LIVE_PRESETS : CAMERA_PRESETS}
      readouts={readouts}
      footer={
        <>
          <span>{note}</span>
          <span>{camera.free ? '드래그로 회전 · 휠로 확대' : camera.hint}</span>
          <span className="mono">{armsNote}</span>
        </>
      }
      notice={online ? notice : {
        title: error ? 'MuJoCo에 연결할 수 없습니다' : 'MuJoCo를 시작하는 중',
        body: error ? '3초마다 다시 시도합니다.' : '처음에는 몇 초 걸립니다.',
        detail: error,
      }}
    >
      <MujocoStream url={url} name="view" alt="MuJoCo에서 FR5 두 팔이 미로판을 기울이는 화면" online={online} instance={state.instance} />
    </ViewportFrame>
  );
}
