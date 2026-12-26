import type { ReactNode } from 'react';
import { CAMERA_PRESETS, type CameraKey } from '../../domain/OrbitCamera';
import type { useOrbitCamera } from '../../hooks/useOrbitCamera';
import { SegmentedControl } from '../SegmentedControl';

export interface Notice {
  title: string;
  body: string;
  detail?: string | null;
}

interface ViewportFrameProps {
  label: string;
  className?: string;
  orbit: ReturnType<typeof useOrbitCamera>;
  /** 시점 버튼. 기본은 판 전체를 보는 세 가지 */
  cameras?: Partial<Record<CameraKey, { label: string }>>;
  /** 위 줄 오른쪽 */
  readouts: ReactNode;
  /** 아래 줄 */
  footer: ReactNode;
  /** 화면을 덮는 안내. 없으면 null */
  notice: Notice | null;
  /** 그림 영역 */
  children: ReactNode;
}

/** 3D 화면의 공통 틀: 시점 버튼, 드래그·휠 영역, 아래 줄, 안내. */
export function ViewportFrame({ label, className = '', orbit: { camera, select, stageProps }, cameras = CAMERA_PRESETS, readouts, footer, notice, children }: ViewportFrameProps) {
  return (
    <section className={`viewport ${className}`} aria-label={label}>
      <div className="viewport-bar">
        <SegmentedControl label="카메라 시점" className="large" options={cameras as Record<CameraKey, { label: string }>} value={camera.key} onPick={select} />
        <div className="readouts mono small">{readouts}</div>
      </div>

      <div className={`stage${camera.free ? ' draggable' : ''}`} {...stageProps}>
        {children}
      </div>

      <div className="viewport-bar muted small">{footer}</div>

      {notice && (
        <div className="overlay">
          <div className="notice">
            <strong>{notice.title}</strong>
            <span className="small-text">{notice.body}</span>
            {notice.detail && <span className="mono small warn">{notice.detail}</span>}
          </div>
        </div>
      )}
    </section>
  );
}
