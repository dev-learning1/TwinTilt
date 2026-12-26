import { useEffect, useState } from 'react';
import type { MujocoState } from '../domain/mujoco';
import { startPolling } from '../domain/polling';

/** 브리지(url)의 상태를 periodMs마다 가져온다. 끊기면 마지막 값을 두고 error를 채운다. */
export function useMujoco<T extends MujocoState>(url: string, empty: T, periodMs = 100) {
  const [state, setState] = useState<T>(empty);
  const [online, setOnline] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(
    () =>
      startPolling<T>({
        url: `${url}/state`,
        periodMs,
        retryMs: 3000,
        timeoutMs: 60_000,
        onData: (next) => {
          setState(next);
          setOnline(true);
          setError(null);
        },
        onError: (message) => {
          setOnline(false);
          setError(message);
        },
      }),
    [url, periodMs],
  );
  return { state, online, error };
}
