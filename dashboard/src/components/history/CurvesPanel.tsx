import type { RunRepository } from '../../domain/RunRepository';
import type { TrainingRun } from '../../domain/TrainingRun';
import { niceMax } from '../../format';
import { Legend } from '../Legend';
import { LineChart } from '../LineChart';
import { Panel } from '../Panel';

type CurvePoint = [step: number, success: number, lengthSec: number];

const CHARTS = [
  { title: '학습 성공률 (%)', label: '실행별 성공률 곡선', tone: 'accent', fixedMax: 100, value: (p: CurvePoint) => p[1] * 100 },
  { title: '평균 에피소드 길이 (s)', label: '실행별 평균 에피소드 길이 곡선', tone: 'violet', fixedMax: null, value: (p: CurvePoint) => p[2] },
];

/** 성공률·에피소드 길이 곡선. 선택한 실행을 강조하고 같은 단계의 실행을 함께 그린다. */
export function CurvesPanel({ repository, selected }: { repository: RunRepository; selected: TrainingRun }) {
  // 선택한 실행을 맨 뒤에 그려 위에 보이게 한다
  const runs = repository.runs
    .filter((run) => run !== selected && run.record.stage === selected.record.stage)
    .concat(selected)
    .filter((run) => run.record.curve.length > 0);
  const points = runs.flatMap((run) => run.record.curve);
  const maxStep = niceMax(Math.max(0, ...points.map((p) => p[0])) / 1e6);
  return (
    <Panel
      label="학습 곡선"
      className="curves"
      title={<>학습 곡선 <span className="muted regular">· 가로축: 환경 스텝 (M)</span></>}
      aside={
        <div className="legends muted small">
          <Legend marker="line-key accent">{selected.name} 성공률</Legend>
          <Legend marker="line-key violet">{selected.name} 에피소드 길이</Legend>
          <Legend marker="line-key">같은 단계의 다른 실행</Legend>
        </div>
      }
    >
      <div className="grid-2">
        {CHARTS.map((chart) => {
          const yMax = chart.fixedMax ?? niceMax(Math.max(0, ...points.map(chart.value)));
          return (
            <figure key={chart.tone}>
              <figcaption>{chart.title}</figcaption>
              <LineChart
                label={chart.label}
                size={[400, 290]}
                plot={{ x0: 36, x1: 392, y0: 260, y1: 12 }}
                x={[0, maxStep]}
                y={[0, yMax]}
                xTicks={[0, maxStep / 2, maxStep].map((value) => ({ value, label: value ? `${value}M` : '0' }))}
                yTicks={[
                  { value: yMax, label: String(yMax) },
                  { value: yMax / 2, label: String(yMax / 2) },
                  { value: 0, label: '0', kind: 'axis' },
                ]}
                series={runs.map((run) => ({
                  key: run.id,
                  kind: run === selected ? chart.tone : 'other',
                  marker: run === selected,
                  points: run.record.curve.map((p): [number, number] => [p[0] / 1e6, chart.value(p)]),
                }))}
              />
            </figure>
          );
        })}
      </div>
      <p className="run-note">
        <span className="mono muted note-name">{selected.name}</span>
        {[
          selected.record.algo.toUpperCase(),
          selected.record.seed !== null && `seed ${selected.record.seed}`,
          selected.record.smoothCoef !== null && `λ = ${selected.record.smoothCoef}`,
          selected.record.envVersion !== null && `ENV_VERSION ${selected.record.envVersion}`,
          selected.record.gitRev && `git ${selected.record.gitRev.slice(0, 7)}${selected.record.gitRev.endsWith('-dirty') ? ' (커밋 안 한 변경 있음)' : ''}`,
        ].filter(Boolean).join(' · ')}
      </p>
    </Panel>
  );
}
