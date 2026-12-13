import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { LiveOptions } from '../src/domain/LiveOptions';
import { MockTwinSource } from '../src/domain/MockTwinSource';
import { HistoryPage } from '../src/pages/HistoryPage';
import { LivePage } from '../src/pages/LivePage';
import { MujocoLivePage } from '../src/pages/MujocoLivePage';
import { EMPTY_STATE } from '../src/domain/mujoco';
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
});
