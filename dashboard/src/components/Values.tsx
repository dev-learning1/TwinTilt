import type { ReactNode } from 'react';

export interface Stat {
  label: string;
  value: ReactNode;
  unit?: string;
  /** 값에 거는 CSS 클래스 (mono, accent, violet) */
  tone?: string;
}

/** 단위가 붙는 큰 숫자. */
export function BigValue({ value, unit, tone = '' }: { value: ReactNode; unit: string; tone?: string }) {
  return (
    <span className={`mono big ${tone}`}>
      {value}
      <span className="unit">{unit}</span>
    </span>
  );
}

/** 이름과 값이 2열로 놓인 묶음. */
export function StatGrid({ stats, className = '' }: { stats: Stat[]; className?: string }) {
  return (
    <div className={`grid-2 stats ${className}`}>
      {stats.map((stat) => (
        <div key={stat.label} className="stack">
          <span className="muted small">{stat.label}</span>
          <span className={`stat-value ${stat.tone ?? ''}`}>
            {stat.value}
            {stat.unit && <span className="unit">{stat.unit}</span>}
          </span>
        </div>
      ))}
    </div>
  );
}
