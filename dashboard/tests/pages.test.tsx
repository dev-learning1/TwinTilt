import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { LiveOptions } from '../src/domain/LiveOptions';
import { MockTwinSource } from '../src/domain/MockTwinSource';
import { HistoryPage } from '../src/pages/HistoryPage';
import { LivePage } from '../src/pages/LivePage';
import { MujocoLivePage } from '../src/pages/MujocoLivePage';
import { RealTwinPage } from '../src/pages/RealTwinPage';
import { ReplayPage } from '../src/pages/ReplayPage';
import { EMPTY_STATE } from '../src/domain/mujoco';
import { EMPTY_LIVE, type LiveState } from '../src/domain/live';
import { EMPTY_REPLAY } from '../src/domain/replay';
import { record } from './fixtures';

const live = (search: string) =>
  renderToStaticMarkup(<LivePage options={new LiveOptions(search)} source={new MockTwinSource()} />);

describe('pages', () => {
  it('mirror 연결 상태에는 오차 패널과 끊김 안내가 없다', () => {
    const html = live('');
    expect(html).not.toContain('Sim2Real');
    expect(html).not.toContain('마지막 프레임');
  });

  it('shadow와 연결 끊김 상태를 보여 준다', () => {
    const html = live('?mode=shadow&conn=disconnected');
    expect(html).toContain('Sim2Real 오차');
    expect(html).toContain('마지막 프레임을 보여 주는 중');
  });

  it('학습 기록은 가장 최근 실행을 고른다', () => {
    const data = { generatedAt: 0, changes: [], error: null, runs: [record({ id: 'a', name: 'run-a' })] };
    const html = renderToStaticMarkup(<HistoryPage data={data} error={null} />);
    expect(html).toContain('run-a');
    expect(html).toContain('주기 평가');
  });

  it('기록이 없거나 읽지 못하면 알려 준다', () => {
    expect(renderToStaticMarkup(<HistoryPage data={null} error={null} />)).toContain('읽는 중');
    expect(renderToStaticMarkup(<HistoryPage data={null} error="실패" />)).toContain('새 기록을 읽지 못했습니다');
  });

  it('MuJoCo 화면은 연결된 뒤에 영상을 받고, 끊기면 알려 준다', () => {
    const page = (online: boolean, error: string | null) =>
      renderToStaticMarkup(
        <MujocoLivePage options={new LiveOptions()} state={{ ...EMPTY_STATE, run: 'G1' }} online={online} error={error} />,
      );
    expect(page(true, null)).toContain('api/mujoco/view.mjpg');
    expect(page(true, null)).toContain('api/mujoco/top.mjpg');
    expect(page(false, '실패')).not.toContain('mjpg');
    expect(page(false, '실패')).toContain('연결할 수 없습니다');
  });

  it('라이브 트윈은 신호가 없으면 알리고, 공은 보일 때만 위치를 적는다', () => {
    const page = (live: Partial<LiveState['live']>) =>
      renderToStaticMarkup(
        <RealTwinPage
          options={new LiveOptions()}
          state={{ ...EMPTY_LIVE, run: 'run_real', ball: { x: 12.3, y: 4 }, live: { ...EMPTY_LIVE.live, ...live } }}
          online
          error={null}
        />,
      );
    const waiting = page({});
    expect(waiting).toContain('실물 로봇의 신호가 없습니다');
    expect(waiting).toContain('api/live/view.mjpg');
    // 카메라 신호가 없으면 MuJoCo 그림 위에 안내판을 띄우고, 기울기는 마지막 값을 적지 않는다
    expect(waiting).toContain('카메라 신호 없음');
    expect(waiting).toContain('api/live/top.mjpg');
    expect(waiting).toContain('Pitch 신호 없음');
    expect(waiting).not.toContain('정상');
    const filmed = page({ connected: true, arms: true, camera: true });
    expect(filmed).toContain('api/live/real.mjpg');
    expect(filmed).not.toContain('카메라 신호 없음');
    expect(filmed).not.toContain('api/live/top.mjpg');
    expect(filmed).toContain('정상');
    const held = page({ connected: true, arms: true, held: true });
    expect(held).not.toContain('신호가 없습니다');
    expect(held).toContain('판 잡음');
    expect(held).toContain('공 안 보임');
    expect(held).not.toContain('%</span>');
    const grippers = { L: { pct: 87, held: true }, R: { pct: 100, held: false } };
    const text = page({ connected: true, arms: true, grippers }).replaceAll('<!-- -->', '');
    expect(text).toContain('왼쪽 그리퍼 87% 잡음');
    expect(text).toContain('오른쪽 그리퍼 100% 안 잡음');
    expect(held).not.toContain('+12.3');
    expect(held).toContain('정책 실행 중 아님');
    expect(page({ connected: true, ballSeen: true })).toContain('+12.3');
  });

  it('실물 기록은 고른 실행의 판과 실패를 보여 준다', () => {
    const episode = (run: string, number: number, success: boolean) =>
      ({ key: `${run}/${number}`, run, number, success, outcome: success ? 'success' : 'timeout', duration: 9.5 });
    const episodes = [episode('new', 1, true), episode('new', 2, false), episode('old', 1, true)];
    const page = (video: boolean) => {
      const state = { ...EMPTY_REPLAY, run: 'new', replay: { ...episodes[1], end: 10.4, paused: false, video } };
      return renderToStaticMarkup(<ReplayPage state={state} online error={null} episodes={episodes} onControl={() => {}} />);
    };
    const html = page(true);
    expect(html).toContain('api/replay/view.mjpg');
    expect(html).toContain('new · 성공 1/2판');
    expect(html).toContain('2판 · 시간 초과 9.5초');
    expect(html.match(/class="episode/g)).toHaveLength(2);
    expect(html).toContain('일시정지');
    expect(html).toContain('api/replay/real.mjpg');
    expect(html).not.toContain('top.mjpg');
    expect(page(false)).toContain('api/replay/top.mjpg');
    expect(page(false)).toContain('실제 영상 없음');
  });
});
