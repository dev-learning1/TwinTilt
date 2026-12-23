import type { ReactNode } from 'react';
import type { Side, Tilt, TwinFrame } from '../../domain/types';
import { AppHeader } from '../AppHeader';
import { ArmJointsPanel } from './ArmJointsPanel';
import { BallPanel, EpisodePanel, TiltPanel } from './TelemetryPanels';
import { TiltHistoryPanel } from './TiltHistoryPanel';

interface LiveLayoutProps {
  /** 머리글에서 표시할 지금 페이지 */
  page?: string;
  viewport: ReactNode;
  joints: Record<Side, number[]>;
  jointsNote: string;
  frame: TwinFrame;
  history: Tilt[];
  /** 텔레메트리 아래에 붙는 패널 (카메라 등) */
  children: ReactNode;
}

/** 데이터 소스와 상관없이 같은 라이브 화면 배치. */
export function LiveLayout({ page = 'index.html', viewport, joints, jointsNote, frame, history, children }: LiveLayoutProps) {
  return (
    <>
      <AppHeader current={page} />
      <main className="live">
        <div className="column main-column">
          {viewport}
          <ArmJointsPanel joints={joints} note={jointsNote} />
        </div>
        <aside className="column side-column" aria-label="텔레메트리">
          <TiltPanel frame={frame} />
          <BallPanel frame={frame} />
          <EpisodePanel frame={frame} />
          <TiltHistoryPanel history={history} />
          {children}
        </aside>
      </main>
    </>
  );
}
