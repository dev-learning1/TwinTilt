export interface PollOptions<T> {
  url: string;
  periodMs: number;
  /** 실패한 뒤 다시 시도하기까지의 시간. 없으면 periodMs */
  retryMs?: number;
  /** 요청 하나를 기다리는 최대 시간. 없으면 제한하지 않는다 */
  timeoutMs?: number;
  onData: (data: T) => void;
  onError: (message: string) => void;
}

/**
 * url의 JSON을 되풀이해 가져온다. 앞 요청이 끝난 뒤에 다음을 예약해 오래 걸려도 겹치지 않는다.
 * 돌려주는 함수를 부르면 멈추고, 그 뒤에는 onData·onError를 부르지 않는다.
 */
export function startPolling<T>(options: PollOptions<T>): () => void {
  const { url, periodMs, retryMs = periodMs, timeoutMs, onData, onError } = options;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let stopped = false;
  const load = async () => {
    let delay = periodMs;
    try {
      const signal = timeoutMs === undefined ? undefined : AbortSignal.timeout(timeoutMs);
      const response = await fetch(url, { signal });
      if (!response.ok) throw new Error((await response.text()) || `HTTP ${response.status}`);
      const data: T = await response.json();
      if (stopped) return;
      onData(data);
    } catch (reason) {
      if (stopped) return;
      onError(reason instanceof Error ? reason.message : String(reason));
      delay = retryMs;
    }
    if (!stopped) timer = setTimeout(load, delay);
  };
  void load();
  return () => {
    stopped = true;
    clearTimeout(timer);
  };
}
