import { CameraPanel } from '../components/live/CameraPanel';
import { Sim2RealPanel } from '../components/live/TelemetryPanels';
import { LiveLayout } from '../components/live/LiveLayout';
import { TwinViewport } from '../components/twin/TwinViewport';
import { ArmKinematics } from '../domain/ArmKinematics';
import type { LiveOptions } from '../domain/LiveOptions';
import type { TwinSource } from '../domain/types';
import { useElapsed } from '../hooks/useElapsed';

const ARMS = { L: new ArmKinematics('L'), R: new ArmKinematics('R') };

/** 모의 데이터로 그리는 라이브 트윈 (?source=mock): 데이터 소스의 프레임을 부품에 나눠 준다. */
export function LivePage({ options, source }: { options: LiveOptions; source: TwinSource }) {
  // 연결이 끊기면 마지막 프레임에서 멈춘다
  const t = useElapsed(options.animate && options.online);
  const frame = source.frame(t);
  const poses = { L: ARMS.L.solve(frame), R: ARMS.R.solve(frame) };
  return (
    <LiveLayout
      viewport={<TwinViewport frame={frame} poses={poses} options={options} />}
      joints={{ L: poses.L.joints, R: poses.R.joints }}
      jointsNote="모의 데이터 · 화면용 2링크 근사"
      frame={frame}
      history={source.tiltHistory(t)}
    >
      {options.shadow && <Sim2RealPanel frame={frame} />}
      <CameraPanel ball={frame.ball} online={options.online} />
    </LiveLayout>
  );
}
