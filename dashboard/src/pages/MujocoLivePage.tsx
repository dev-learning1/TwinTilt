import { LiveLayout } from '../components/live/LiveLayout';
import { MujocoCameraPanel } from '../components/live/MujocoCameraPanel';
import { MujocoViewport } from '../components/twin/MujocoViewport';
import type { LiveOptions } from '../domain/LiveOptions';
import type { MujocoState } from '../domain/mujoco';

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
      viewport={<MujocoViewport state={state} online={online} error={error} initialCamera={options.camera} />}
      joints={state.joints}
      jointsNote="MuJoCo 시뮬레이션 · IK로 계산한 값"
      frame={state}
      history={state.history}
    >
      <MujocoCameraPanel ball={state.ball} online={online} instance={state.instance} />
    </LiveLayout>
  );
}
