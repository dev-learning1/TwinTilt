import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { startPolling } from '../src/domain/polling';

const ok = (body: unknown) => new Response(JSON.stringify(body));

describe('startPolling', () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it('앞 요청이 끝난 뒤 periodMs 뒤에 다시 가져온다', async () => {
    const fetch = vi.fn().mockImplementation(async () => ok({ n: 1 }));
    vi.stubGlobal('fetch', fetch);
    const onData = vi.fn();
    const stop = startPolling({ url: 'x', periodMs: 100, onData, onError: vi.fn() });
    await vi.advanceTimersByTimeAsync(0);
    expect(fetch).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(100);
    expect(fetch).toHaveBeenCalledTimes(2);
    expect(onData).toHaveBeenLastCalledWith({ n: 1 });
    stop();
  });

  it('실패하면 본문(없으면 상태 코드)을 알리고 retryMs 뒤에 다시 시도한다', async () => {
    const fetch = vi.fn().mockImplementation(async () => new Response('', { status: 503 }));
    vi.stubGlobal('fetch', fetch);
    const onError = vi.fn();
    const stop = startPolling({ url: 'x', periodMs: 100, retryMs: 3000, onData: vi.fn(), onError });
    await vi.advanceTimersByTimeAsync(0);
    expect(onError).toHaveBeenCalledWith('HTTP 503');
    await vi.advanceTimersByTimeAsync(2999);
    expect(fetch).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(1);
    expect(fetch).toHaveBeenCalledTimes(2);
    stop();
  });

  it('멈춘 뒤에는 콜백을 부르지 않고 다시 요청하지 않는다', async () => {
    const fetch = vi.fn().mockImplementation(async () => ok({}));
    vi.stubGlobal('fetch', fetch);
    const onData = vi.fn();
    const stop = startPolling({ url: 'x', periodMs: 100, onData, onError: vi.fn() });
    stop();
    await vi.advanceTimersByTimeAsync(1000);
    expect(onData).not.toHaveBeenCalled();
    expect(fetch).toHaveBeenCalledTimes(1);
  });
});
