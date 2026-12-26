import { LiveLayout } from '../components/live/LiveLayout';
import { MujocoCameraPanel } from '../components/live/MujocoCameraPanel';
import { RealCameraPanel } from '../components/live/RealCameraPanel';
import { ReplayControls } from '../components/live/ReplayControls';
import { MujocoViewport } from '../components/twin/MujocoViewport';
import { REPLAY_URL } from '../domain/mujoco';
import { outcomeLabel, type ReplayEpisode, type ReplayState } from '../domain/replay';

interface ReplayPageProps {
  state: ReplayState;
  online: boolean;
  error: string | null;
  episodes: ReplayEpisode[];
  onControl: (query: Record<string, string>) => void;
}

/** 실물 실행 기록을 MuJoCo로 다시 보는 화면. 모든 값이 실물에서 잰 값이다. */
export function ReplayPage({ state, online, error, episodes, onControl }: ReplayPageProps) {
  const { replay } = state;
  return (
    <LiveLayout
      page="replay.html"
      viewport={
        <>
          <MujocoViewport
            url={REPLAY_URL}
            state={state}
            online={online}
            error={error}
            initialCamera="oblique"
            readouts={
              <>
                <span>실물 · {state.run || '-'}</span>
                <span>{replay.number}판 · {outcomeLabel(replay)} {replay.duration.toFixed(1)}초</span>
              </>
            }
            note="실물 로봇에서 잰 값을 그대로 그림 · 물리 계산 없음"
            armsNote="팔은 측정한 관절 각도"
          />
          <ReplayControls episodes={episodes} state={state} onControl={onControl} />
        </>
      }
      joints={state.joints}
      jointsNote="실물 로봇에서 측정한 값"
      frame={state}
      history={state.history}
    >
      {replay.video ? (
        <RealCameraPanel url={REPLAY_URL} ball={state.ball} online={online} instance={state.instance} />
      ) : (
        <MujocoCameraPanel url={REPLAY_URL} ball={state.ball} online={online} instance={state.instance} aside="MuJoCo 화면 · 이 판은 실제 영상 없음" />
      )}
    </LiveLayout>
  );
}
