import type { RunRecord } from './history';
import type { Tone } from './types';

export const STATUS: Record<RunRecord['status'], { label: string; tone: Tone }> = {
  run: { label: '학습 중', tone: 'ok' },
  done: { label: '완료', tone: 'plain' },
  stop: { label: '중단', tone: 'error' },
};

export type RunStatus = RunRecord['status'];

/** 학습 실행 한 번. */
export class TrainingRun {
  constructor(readonly record: RunRecord) {}

  get id() {
    return this.record.id;
  }

  get name() {
    return this.record.name;
  }

  /** 가장 최근 평가. */
  get lastEval() {
    return this.record.evals[this.record.evals.length - 1];
  }
}
