import type { TrainingRun } from '../../domain/TrainingRun';
import { dateTime, duration, millions, percent } from '../../format';

/** 상세 패널과 목록 표가 같은 형식을 쓰도록 한곳에서 만든다. */
export const runFields = ({ record }: TrainingRun) => ({
  group: record.group,
  stage: record.stage === null ? '-' : `${record.stage}단계`,
  date: dateTime(record.startedAt),
  duration: record.durationSec === null ? '-' : duration(record.durationSec),
  steps: millions(record.steps),
  success: record.success === null ? '-' : percent(record.success),
  length: record.lengthSec === null ? '-' : `${record.lengthSec.toFixed(2)} s`,
});
