import type { ReactNode } from 'react';
import type { Point } from '../../domain/types';
import { signed } from '../../format';
import { Panel } from '../Panel';
import type { Notice } from '../twin/ViewportFrame';

interface CameraFrameProps {
  label: string;
  title: string;
  aside: ReactNode;
  /** 공이 안 보이면 null */
  ball: Point | null;
  /** 끊겼을 때 덮는 글. 연결 중이면 null */
  offline: string | null;
  /** 그림을 흐리게 덮는 안내판 */
  notice?: Notice | null;
  /** 그림과 그 위의 표시 */
  children: ReactNode;
}

/** 위에서 본 화면의 공통 틀: 그림, 공 좌표, 끊김 안내. */
export function CameraFrame({ label, title, aside, ball, offline, notice = null, children }: CameraFrameProps) {
  return (
    <Panel label={label} title={title} className="camera" aside={aside}>
      <div className="cam-frame">
        {children}
        <span className="cam-text bottom-left ink">{ball ? `(${signed(ball.x)}, ${signed(ball.y)}) mm` : '공 안 보임'}</span>
        {!offline && notice && (
          <div className="overlay">
            <div className="notice compact">
              <strong>{notice.title}</strong>
              <span className="small-text">{notice.body}</span>
            </div>
          </div>
        )}
        {offline && (
          <div className="overlay dim">
            <strong className="warn">{offline}</strong>
          </div>
        )}
      </div>
    </Panel>
  );
}
