import { STATUS, type RunStatus } from '../../domain/TrainingRun';

export function StatusChip({ status }: { status: RunStatus }) {
  return <span className={`chip ${STATUS[status].tone}`}>{STATUS[status].label}</span>;
}
