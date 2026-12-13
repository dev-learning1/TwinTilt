import type { ArmPose } from '../../domain/ArmKinematics';
import { MODES, type LiveOptions } from '../../domain/LiveOptions';
import type { Side, TwinFrame } from '../../domain/types';
import { useOrbitCamera } from '../../hooks/useOrbitCamera';
import { Legend } from '../Legend';
import { ArmView } from './ArmView';
import { BoardView } from './BoardView';
import { ViewportFrame } from './ViewportFrame';

interface TwinViewportProps {
  frame: TwinFrame;
  poses: Record<Side, ArmPose>;
  options: LiveOptions;
}

/** 3D 트윈 화면 (모의 데이터): 팔과 판, 범례, 연결 끊김 안내. */
export function TwinViewport({ frame, poses, options }: TwinViewportProps) {
  const orbit = useOrbitCamera(options.camera);
  const { camera, dragging } = orbit;
  const time = frame.episodeTime.toFixed(1);
  return (
    <ViewportFrame
      label="3D 트윈 화면"
      orbit={orbit}
      readouts={
        <>
          <span>{MODES[options.mode].label}</span>
          <span>프레임 30 Hz · UI 10 Hz</span>
          <span className="ink">t = {time} s</span>
        </>
      }
      footer={
        <>
          <div className="legends">
            <Legend marker="swatch real">실물 공 (카메라)</Legend>
            {options.showArms && <Legend marker="swatch arm">FR5 × 2</Legend>}
            {options.shadow && <Legend marker="swatch sim">시뮬레이션 공 (mj_step)</Legend>}
          </div>
          <span>{camera.hint}</span>
          <span className="mono">MuJoCo 좌표 · +X 오른쪽 · +Y 위</span>
        </>
      }
      notice={options.online ? null : {
        title: '마지막 프레임을 보여 주는 중',
        body: `t = ${time} s에서 멈췄습니다. 서버에 다시 연결되면 실시간 화면으로 돌아갑니다.`,
        detail: options.connection.detail,
      }}
    >
      <div className={`g3d world${dragging ? ' dragging' : ''}`} style={{ transform: camera.worldTransform }}>
        <div className="abs floor" />
        {options.showArms && (['L', 'R'] as const).map((side) => <ArmView key={side} side={side} pose={poses[side]} />)}
        <BoardView frame={frame} camera={camera} shadow={options.shadow} />
      </div>
    </ViewportFrame>
  );
}
