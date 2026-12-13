import { useEffect, useState } from 'react';

/** running인 동안 periodMs마다 늘어나는 경과 시간(초). */
export function useElapsed(running: boolean, periodMs = 50) {
  const [time, setTime] = useState(0);
  useEffect(() => {
    if (!running) return;
    const timer = setInterval(() => setTime((t) => t + periodMs / 1000), periodMs);
    return () => clearInterval(timer);
  }, [running, periodMs]);
  return time;
}
