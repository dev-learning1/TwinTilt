import type { ReactNode } from 'react';

export interface Column {
  label: string;
  width: string;
  numeric?: boolean;
}

export interface Row {
  key: string;
  cells: ReactNode[];
  selected?: boolean;
}

/** 첫 열이 행 제목인 표. */
export function DataTable({ columns, rows, className = '' }: { columns: Column[]; rows: Row[]; className?: string }) {
  const align = (column: Column) => (column.numeric ? 'num' : undefined);
  return (
    <div className="table-scroll">
      <table className={`data-table ${className}`}>
        <thead>
          <tr>
            {columns.map((column) => (
              <th key={column.label} scope="col" style={{ width: column.width }} className={align(column)}>
                {column.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.key} className={row.selected ? 'selected' : undefined}>
              {row.cells.map((cell, i) => {
                const Cell = i === 0 ? 'th' : 'td';
                return (
                  <Cell key={columns[i].label} scope={i === 0 ? 'row' : undefined} className={align(columns[i])}>
                    {cell}
                  </Cell>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
