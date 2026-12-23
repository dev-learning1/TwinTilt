import { useEffect, useState } from 'react';
import { REPLAY_URL } from '../domain/mujoco';
import { startPolling } from '../domain/polling';
import type { ReplayEpisode } from '../domain/replay';

/** 실물 기록 목록. 새로 기록한 판도 보이게 가끔 다시 읽는다. */
export function useReplayEpisodes(periodMs = 10_000) {
  const [episodes, setEpisodes] = useState<ReplayEpisode[]>([]);
  useEffect(
    () => startPolling<ReplayEpisode[]>({ url: `${REPLAY_URL}/episodes`, periodMs, retryMs: 3000, onData: setEpisodes, onError: () => {} }),
    [periodMs],
  );
  return episodes;
}
