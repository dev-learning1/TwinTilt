import type { ReactNode } from 'react';

interface PanelProps {
  title?: ReactNode;
  /** 제목 오른쪽 영역 */
  aside?: ReactNode;
  label?: string;
  className?: string;
  children?: ReactNode;
}

/** 제목과 보조 영역이 있는 카드. 대부분의 패널이 이것을 쓴다. */
export function Panel({ title, aside, label, className = '', children }: PanelProps) {
  return (
    <section className={`panel ${className}`} aria-label={label}>
      {(title || aside) && (
        <div className="panel-head">
          {title && <h2>{title}</h2>}
          {typeof aside === 'string' ? <span className="muted small">{aside}</span> : aside}
        </div>
      )}
      {children}
    </section>
  );
}
