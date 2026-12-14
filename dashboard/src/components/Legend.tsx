import type { ReactNode } from 'react';

/** 색 표시 + 설명 한 쌍. marker는 CSS 클래스 (예: "line-key accent"). */
export function Legend({ marker, children }: { marker: string; children: ReactNode }) {
  return (
    <span className="legend">
      <span className={marker} />
      {children}
    </span>
  );
}
