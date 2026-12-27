import { useEffect, useState } from 'react';
import { startPolling } from '../domain/polling';
import type { TrainAction, TrainState } from '../domain/train';

const URL = 'api/train';

/** 학습 상태를 3초마다 가져오고, 시작·중지·이어서를 보낸다. send는 성공하면 새 상태를, 실패하면 null을 준다. */
export function useTraining() {
  const [state, setState] = useState<TrainState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => startPolling<TrainState>({ url: URL, periodMs: 3000, onData: setState, onError: () => {} }), []);

  const send = async (action: TrainAction, request?: object): Promise<TrainState | null> => {
    setBusy(true);
    setError(null);
    try {
      const response = await fetch(URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action, request }),
      });
      const body = await response.json();
      if (!response.ok) throw new Error(body.error ?? `HTTP ${response.status}`);
      setState(body);
      return body;
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
      return null;
    } finally {
      setBusy(false);
    }
  };
  return { state, error, busy, send };
}
