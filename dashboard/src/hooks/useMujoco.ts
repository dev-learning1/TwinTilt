import { useEffect, useState } from 'react';
import { EMPTY_STATE, MUJOCO_URL, type MujocoState } from '../domain/mujoco';
import { startPolling } from '../domain/polling';

/** MuJoCo 브리지의 상태를 periodMs마다 가져온다. 끊기면 마지막 값을 두고 error를 채운다. */
export function useMujoco(periodMs = 100) {
  const [state, setState] = useState<MujocoState>(EMPTY_STATE);
  const [online, setOnline] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(
    () =>
      startPolling<MujocoState>({
        url: `${MUJOCO_URL}/state`,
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
    [periodMs],
  );
  return { state, online, error };
}
