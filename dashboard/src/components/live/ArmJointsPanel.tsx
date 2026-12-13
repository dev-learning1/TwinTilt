import type { Side } from '../../domain/types';
import { signed } from '../../format';
import { DataTable, type Column } from '../DataTable';
import { Panel } from '../Panel';

const ARMS: [Side, string][] = [['L', '왼팔'], ['R', '오른팔']];
const COLUMNS: Column[] = [
  { label: '팔', width: '16%' },
  ...[1, 2, 3, 4, 5, 6].map((n) => ({ label: `J${n}`, width: '14%', numeric: true })),
];

/** joints: 팔마다 J1~J6 [deg]. note: 값이 어디서 온 것인지. */
export function ArmJointsPanel({ joints, note }: { joints: Record<Side, number[]>; note: string }) {
  const rows = ARMS.map(([side, name]) => ({
    key: side,
    cells: [name, ...joints[side].map((joint) => signed(joint))],
  }));
  return (
    <Panel
      label="팔 관절"
      title={<>팔 관절 <span className="muted regular">deg</span></>}
      aside={<span className="mono muted small">{note}</span>}
    >
      <DataTable columns={COLUMNS} rows={rows} className="joints" />
    </Panel>
  );
}
