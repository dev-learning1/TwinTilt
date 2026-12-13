import type { ConfigChange } from '../../domain/history';
import { dateTime } from '../../format';
import { Panel } from '../Panel';

export function ChangeLogPanel({ changes }: { changes: ConfigChange[] }) {
  return (
    <Panel label="설정 변경 기록" title="설정 변경 기록" aside="설정 값이 처음 쓰인 실행">
      {changes.length === 0 && <span className="muted small">아직 없음</span>}
      <ol className="timeline">
        {changes.map((change) => (
          <li key={`${change.name}-${change.startedAt}`}>
            <span className="mono muted small">{dateTime(change.startedAt)}</span>
            <strong>{change.name}</strong>
            <span className="muted small">{change.detail}</span>
          </li>
        ))}
      </ol>
    </Panel>
  );
}
