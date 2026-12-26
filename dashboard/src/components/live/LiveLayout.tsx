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
  /** 공이 보이는지. 안 보이면 위치 대신 '–'를 적는다 */
  ballSeen?: boolean;
  /** 정책이 미로를 푸는 중인지 */
  running?: boolean;
  /** 지금 기울기를 아는지. 모르면 값 대신 '–'를 적는다 */
  tiltKnown?: boolean;
  /** 기울기를 어디서 쟀는지 */
  tiltNote?: string;
  /** 텔레메트리 아래에 붙는 패널 (카메라 등) */
  children: ReactNode;
}

/** 데이터 소스와 상관없이 같은 라이브 화면 배치. */
export function LiveLayout({
  page = 'index.html',
  viewport,
  joints,
  jointsNote,
  frame,
  history,
  ballSeen = true,
  running = true,
  tiltKnown = true,
  tiltNote,
  children,
}: LiveLayoutProps) {
  return (
    <>
      <AppHeader current={page} />
      <main className="live">
        <div className="column main-column">
          {viewport}
          <ArmJointsPanel joints={joints} note={jointsNote} />
        </div>
        <aside className="column side-column" aria-label="텔레메트리">
          <TiltPanel frame={frame} known={tiltKnown} note={tiltNote} />
          <BallPanel frame={frame} seen={ballSeen} />
          <EpisodePanel frame={frame} running={running} />
          <TiltHistoryPanel history={history} current={tiltKnown} />
          {children}
        </aside>
      </main>
    </>
  );
}
