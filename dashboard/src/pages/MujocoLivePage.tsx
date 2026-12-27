import { LiveLayout } from '../components/live/LiveLayout';
import { MujocoCameraPanel } from '../components/live/MujocoCameraPanel';
import { SimControls } from '../components/live/SimControls';
import { MujocoViewport } from '../components/twin/MujocoViewport';
import type { LiveOptions } from '../domain/LiveOptions';
import { MUJOCO_URL } from '../domain/mujoco';
import type { SimState } from '../domain/sim';

interface MujocoLivePageProps {
  options: LiveOptions;
  state: SimState;
  online: boolean;
  error: string | null;
  onControl: (query: Record<string, string>) => void;
}

/** 학습한 정책을 골라 시작하는 시뮬레이션. 화면의 모든 값이 시뮬레이션에서 온다. */
export function MujocoLivePage({ options, state, online, error, onControl }: MujocoLivePageProps) {
  return (
    <LiveLayout
      page="index.html?source=sim"
      viewport={
        <>
          <MujocoViewport
            url={MUJOCO_URL}
            state={state}
            online={online}
            error={error}
            initialCamera={options.camera}
            readouts={
              <>
                <span>MuJoCo · {state.run || '-'}</span>
                {state.play.actionScale !== null && <span>행동 크기 {state.play.actionScale}</span>}
                <span className="ink">t = {state.t.toFixed(1)} s</span>
              </>
            }
            note="학습한 정책이 푸는 시뮬레이션 · 실물 로봇과 연결되지 않음"
            armsNote="팔은 판 자세를 IK로 따라감"
          />
          <SimControls state={state} online={online} onControl={onControl} />
        </>
      }
      joints={state.joints}
      jointsNote="MuJoCo 시뮬레이션 · IK로 계산한 값"
      frame={state}
      history={state.history}
      running={state.play.running}
    >
      <MujocoCameraPanel url={MUJOCO_URL} ball={state.ball} online={online} instance={state.instance} />
    </LiveLayout>
  );
}
