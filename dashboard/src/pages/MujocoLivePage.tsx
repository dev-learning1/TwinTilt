import { LiveLayout } from '../components/live/LiveLayout';
import { MujocoCameraPanel } from '../components/live/MujocoCameraPanel';
import { MujocoViewport } from '../components/twin/MujocoViewport';
import type { LiveOptions } from '../domain/LiveOptions';
import { MUJOCO_URL, type MujocoState } from '../domain/mujoco';

interface MujocoLivePageProps {
  options: LiveOptions;
  state: MujocoState;
  online: boolean;
  error: string | null;
}

/** MuJoCo 시뮬레이션에 연동한 라이브 트윈. 화면의 모든 값이 시뮬레이션에서 온다. */
export function MujocoLivePage({ options, state, online, error }: MujocoLivePageProps) {
  return (
    <LiveLayout
      viewport={
        <MujocoViewport
          url={MUJOCO_URL}
          state={state}
          online={online}
          error={error}
          initialCamera={options.camera}
          readouts={
            <>
              <span>MuJoCo · {state.run || '-'}</span>
              <span>성공 {state.successes} / {state.episodes}</span>
              <span className="ink">t = {state.t.toFixed(1)} s</span>
            </>
          }
          note="학습한 정책이 푸는 시뮬레이션 · 실물 로봇과 연결되지 않음"
          armsNote="팔은 판 자세를 IK로 따라감"
        />
      }
      joints={state.joints}
      jointsNote="MuJoCo 시뮬레이션 · IK로 계산한 값"
      frame={state}
      history={state.history}
    >
      <MujocoCameraPanel url={MUJOCO_URL} ball={state.ball} online={online} instance={state.instance} />
    </LiveLayout>
  );
}
