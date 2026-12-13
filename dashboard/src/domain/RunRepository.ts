import type { RunRecord } from './history';
import { TrainingRun, type RunStatus } from './TrainingRun';

/** 학습 실행 모음과 요약 값. 최근에 시작한 실행이 앞이다. */
export class RunRepository {
  readonly runs: TrainingRun[];

  constructor(records: RunRecord[]) {
    this.runs = records
      .map((record) => new TrainingRun(record))
      .sort((a, b) => (b.record.startedAt ?? 0) - (a.record.startedAt ?? 0));
  }

  /** 없으면 가장 최근 실행. 실행이 하나도 없으면 undefined. */
  find(id: string | null): TrainingRun | undefined {
    return this.runs.find((run) => run.id === id) ?? this.runs[0];
  }

  count(status: RunStatus) {
    return this.runs.filter((run) => run.record.status === status).length;
  }

  get totalSteps() {
    return this.runs.reduce((sum, run) => sum + run.record.steps, 0);
  }

  /** 평가를 통과한 실행 수 (마지막 평가 성공률 100%). */
  get passed() {
    return this.runs.filter((run) => run.lastEval?.success === 1).length;
  }

  get active() {
    return this.runs.find((run) => run.record.status === 'run');
  }
}
