import { useState } from 'react';
import { paginate } from '../../domain/paginate';
import type { RunRepository } from '../../domain/RunRepository';
import type { TrainingRun } from '../../domain/TrainingRun';
import { DataTable, type Column } from '../DataTable';
import { Pager } from '../Pager';
import { Panel } from '../Panel';
import { runFields } from './runFields';
import { StatusChip } from './StatusChip';

const COLUMNS: Column[] = [
  { label: '실행', width: '22%' },
  { label: '묶음', width: '13%' },
  { label: '시작', width: '15%' },
  { label: '커리큘럼', width: '10%' },
  { label: '환경 스텝', width: '10%', numeric: true },
  { label: '성공률', width: '9%', numeric: true },
  { label: '평균 길이', width: '10%', numeric: true },
  { label: '상태', width: '11%' },
];

const PAGE_SIZE = 10;

interface RunTablePanelProps {
  repository: RunRepository;
  selected: TrainingRun;
  onPick: (id: string) => void;
}

export function RunTablePanel({ repository, selected, onPick }: RunTablePanelProps) {
  const [requested, setPage] = useState(1);
  const { page, pageCount, items } = paginate(repository.runs, requested, PAGE_SIZE);
  const rows = items.map((run) => {
    const fields = runFields(run);
    return {
      key: run.id,
      selected: run === selected,
      cells: [
        <button type="button" className="run-button mono" aria-pressed={run === selected} onClick={() => onPick(run.id)}>
          {run.name}
        </button>,
        fields.group,
        <span className="mono">{fields.date}</span>,
        fields.stage,
        fields.steps,
        fields.success,
        fields.length,
        <StatusChip status={run.record.status} />,
      ],
    };
  });
  return (
    <Panel label="학습 실행 목록" title="학습 실행" aside="이름을 누르면 위 곡선과 상세가 바뀝니다">
      <DataTable columns={COLUMNS} rows={rows} className="runs" />
      <Pager label="학습 실행 쪽" page={page} pageCount={pageCount} onPick={setPage} />
    </Panel>
  );
}
