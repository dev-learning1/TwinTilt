import { useEffect, useState } from 'react';
import type { HistoryData } from '../domain/history';
import { startPolling } from '../domain/polling';

/** periodMs마다 학습 기록을 다시 가져온다. 실패하면 마지막으로 받은 값을 둔다. */
export function useHistory(url = 'api/history', periodMs = 15_000) {
  const [data, setData] = useState<HistoryData | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(
    () =>
      startPolling<HistoryData>({
        url,
        periodMs,
        onData: (next) => {
          setData(next);
          setError(next.error);
        },
        onError: setError,
      }),
    [url, periodMs],
  );
  return { data, error };
}
