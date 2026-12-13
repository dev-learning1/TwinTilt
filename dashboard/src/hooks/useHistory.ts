import { useEffect, useState } from 'react';
import type { HistoryData } from '../domain/history';

/** periodMs마다 학습 기록을 다시 가져온다. 실패하면 마지막으로 받은 값을 둔다. */
export function useHistory(url = 'api/history', periodMs = 15_000) {
  const [data, setData] = useState<HistoryData | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout>;
    let stopped = false;
    const load = async () => {
      try {
        const response = await fetch(url);
        if (!response.ok) throw new Error(await response.text());
        const next: HistoryData = await response.json();
        if (stopped) return;
        setData(next);
        setError(next.error);
      } catch (reason) {
        if (!stopped) setError(reason instanceof Error ? reason.message : String(reason));
      }
      // 앞 요청이 끝난 뒤에 다음을 예약해, 오래 걸려도 겹치지 않는다
      if (!stopped) timer = setTimeout(load, periodMs);
    };
    void load();
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [url, periodMs]);
  return { data, error };
}
