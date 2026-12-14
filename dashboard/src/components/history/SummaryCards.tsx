import type { ReactNode } from 'react';
import type { RunRepository } from '../../domain/RunRepository';
import { millions } from '../../format';
import { Panel } from '../Panel';
import { ProgressBar } from '../ProgressBar';
import { BigValue } from '../Values';

function Card({ label, children }: { label: string; children: ReactNode }) {
  return (
    <Panel className="card">
      <span className="muted small">{label}</span>
      {children}
    </Panel>
  );
}

const Note = ({ children }: { children: ReactNode }) => <span className="muted small">{children}</span>;

/** 실행 수, 누적 스텝, 평가 통과, 지금 학습 중인 실행. */
export function SummaryCards({ repository }: { repository: RunRepository }) {
  const { runs, passed, active } = repository;
  return (
    <div className="summary">
      <Card label="학습 실행">
        <BigValue value={runs.length} unit="회" />
        <Note>완료 {repository.count('done')} · 학습 중 {repository.count('run')} · 중단 {repository.count('stop')}</Note>
      </Card>
      <Card label="누적 환경 스텝">
        <BigValue value={(repository.totalSteps / 1e6).toFixed(1)} unit="M" />
        <Note>MuJoCo 시뮬레이션 기준</Note>
      </Card>
      <Card label="마지막 평가 성공률 100%">
        <BigValue value={passed} unit={`/ ${runs.length}회`} tone="accent" />
        <Note>학습 중 주기 평가 기준</Note>
      </Card>
      <Card label="지금 학습 중">
        {active ? (
          <>
            <span className="mono active-run">
              {active.name}{' '}
              <span className="muted small">
                {millions(active.record.steps)}
                {active.record.totalSteps && ` / ${millions(active.record.totalSteps)}`}
              </span>
            </span>
            {active.record.totalSteps && (
              <ProgressBar label="학습 진행" value={Math.min(active.record.steps, active.record.totalSteps)} max={active.record.totalSteps} tone="accent" />
            )}
          </>
        ) : (
          <Note>없음</Note>
        )}
      </Card>
    </div>
  );
}
