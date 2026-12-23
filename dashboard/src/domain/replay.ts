import { EMPTY_STATE, type MujocoState } from './mujoco';

/** /api/replay/episodes의 한 줄: run_real이 기록한 한 판. */
export interface ReplayEpisode {
  /** <실행>/<번호> */
  key: string;
  run: string;
  number: number;
  outcome: string;
  success: boolean;
  /** 판이 끝날 때까지의 시간 [s] */
  duration: number;
}

/** /api/replay/state가 주는 형식 (scripts/mujoco_bridge.py의 ReplaySource). */
export interface ReplayState extends MujocoState {
  replay: Omit<ReplayEpisode, 'run'> & {
    /** 기록의 끝 [s]. 판이 끝난 뒤 수평으로 되돌리는 동작까지 들어 있다 */
    end: number;
    paused: boolean;
    /** 실제 카메라 영상이 있는 판인지 */
    video: boolean;
  };
}

export const EMPTY_REPLAY: ReplayState = {
  ...EMPTY_STATE,
  replay: { key: '', number: 0, outcome: '', success: false, duration: 0, end: 0, paused: true, video: false },
};

const OUTCOMES: Record<string, string> = { success: '성공', timeout: '시간 초과' };

export const outcomeLabel = ({ outcome }: { outcome: string }) => OUTCOMES[outcome] ?? (outcome || '-');

/** 실행 이름 → 그 실행의 판들. 받은 순서(최근 실행부터)를 지킨다. */
export function groupByRun(episodes: ReplayEpisode[]): Map<string, ReplayEpisode[]> {
  const runs = new Map<string, ReplayEpisode[]>();
  for (const episode of episodes) runs.set(episode.run, [...(runs.get(episode.run) ?? []), episode]);
  return runs;
}
