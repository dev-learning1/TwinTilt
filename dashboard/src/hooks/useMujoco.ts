import { useEffect, useState } from 'react';
import { EMPTY_STATE, MUJOCO_URL, type MujocoState } from '../domain/mujoco';

/** MuJoCo 브리지의 상태를 periodMs마다 가져온다. 끊기면 마지막 값을 두고 error를 채운다. */
export function useMujoco(periodMs = 100) {
  const [state, setState] = useState<MujocoState>(EMPTY_STATE);
  const [online, setOnline] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout>;
    let stopped = false;
    const load = async () => {
      let delay = periodMs;
      try {
        const response = await fetch(`${MUJOCO_URL}/state`, { signal: AbortSignal.timeout(60_000) });
        if (!response.ok) throw new Error((await response.text()) || `HTTP ${response.status}`);
        const next: MujocoState = await response.json();
        if (stopped) return;
        setState(next);
        setOnline(true);
        setError(null);
      } catch (reason) {
        if (stopped) return;
        setOnline(false);
        setError(reason instanceof Error ? reason.message : String(reason));
        delay = 3000;
      }
      timer = setTimeout(load, delay);
    };
    void load();
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [periodMs]);
  return { state, online, error };
}
