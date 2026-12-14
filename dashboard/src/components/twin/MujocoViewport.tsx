import { useEffect } from 'react';
import { MUJOCO_URL, type MujocoState } from '../../domain/mujoco';
import type { CameraKey } from '../../domain/OrbitCamera';
import { useOrbitCamera } from '../../hooks/useOrbitCamera';
import { MujocoStream } from '../live/MujocoStream';
import { ViewportFrame } from './ViewportFrame';

interface MujocoViewportProps {
  state: MujocoState;
  online: boolean;
  error: string | null;
  initialCamera: CameraKey;
}

/** MuJoCo 영상 화면. 시점 버튼·드래그·휠 값을 브리지의 카메라에 보낸다. */
export function MujocoViewport({ state, online, error, initialCamera }: MujocoViewportProps) {
  const orbit = useOrbitCamera(initialCamera);
  const { camera } = orbit;
  const { tilt, spin, zoom } = camera;

  useEffect(() => {
    if (online) void fetch(`${MUJOCO_URL}/camera?tilt=${tilt}&spin=${spin}&zoom=${zoom}`).catch(() => {});
  }, [online, state.instance, tilt, spin, zoom]);

  return (
    <ViewportFrame
      label="MuJoCo 화면"
      className="mujoco"
      orbit={orbit}
      readouts={
        <>
          <span>MuJoCo · {state.run || '-'}</span>
          <span>성공 {state.successes} / {state.episodes}</span>
          <span className="ink">t = {state.t.toFixed(1)} s</span>
        </>
      }
      footer={
        <>
          <span>학습한 정책이 푸는 시뮬레이션 · 실물 로봇과 연결되지 않음</span>
          <span>{camera.free ? '드래그로 회전 · 휠로 확대' : camera.hint}</span>
          <span className="mono">팔은 판 자세를 IK로 따라감</span>
        </>
      }
      notice={online ? null : {
        title: error ? 'MuJoCo에 연결할 수 없습니다' : 'MuJoCo를 시작하는 중',
        body: error ? '3초마다 다시 시도합니다.' : '처음에는 몇 초 걸립니다.',
        detail: error,
      }}
    >
      <MujocoStream name="view" alt="MuJoCo에서 FR5 두 팔이 미로판을 기울이는 화면" online={online} instance={state.instance} />
    </ViewportFrame>
  );
}
