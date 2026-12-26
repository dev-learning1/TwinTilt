import { describe, expect, it } from 'vitest';
import { ArmKinematics } from '../src/domain/ArmKinematics';
import { CameraProjection } from '../src/domain/CameraProjection';
import { LiveOptions } from '../src/domain/LiveOptions';
import { MockTwinSource } from '../src/domain/MockTwinSource';
import { OrbitCamera } from '../src/domain/OrbitCamera';
import { RunRepository } from '../src/domain/RunRepository';
import { record } from './fixtures';
import { paginate } from '../src/domain/paginate';
import { dateTime, niceMax, signed } from '../src/format';

describe('domain', () => {
  it('signed는 부호를 항상 붙인다', () => {
    expect(signed(3.14)).toBe('+3.1');
    expect(signed(-2, 0)).toBe('−2');
  });

  it('모의 데이터의 처음 프레임과 기록의 마지막 값이 맞다', () => {
    const source = new MockTwinSource();
    expect(source.frame(0)).toMatchObject({ pitch: 8, roll: 5 });
    expect(source.frame(0).ball.x).toBeCloseTo((168 * 300) / 440);
    const history = source.tiltHistory(3);
    expect(history).toHaveLength(61);
    expect(history[60].pitch).toBeCloseTo(source.frame(3).pitch);
  });

  it('양팔의 J6은 roll과 부호가 반대·같다', () => {
    expect(new ArmKinematics('L').solve({ pitch: 0, roll: 4 }).joints[5]).toBe(-4);
    expect(new ArmKinematics('R').solve({ pitch: 0, roll: 4 }).joints[5]).toBe(4);
  });

  it('판 모서리는 카메라 화면의 사다리꼴 모서리다', () => {
    const projection = new CameraProjection();
    expect(projection.project(-150, 150)).toEqual([78, 22]);
    expect(projection.project(150, -150)).toEqual([262, 166]);
  });

  it('시점은 free에서만 바뀐다', () => {
    const top = OrbitCamera.preset('top');
    expect(top.rotate(10, 10)).toBe(top);
    expect(top.scale(-500)).toBe(top);
    const turned = OrbitCamera.preset('free').rotate(10, 1000);
    expect([turned.tilt, turned.spin]).toEqual([0, 30]);
    const grip = OrbitCamera.preset('gripR');
    expect([top.target, grip.target, OrbitCamera.preset('gripL').target]).toEqual(['board', 'grip_r', 'grip_l']);
    expect(grip.rotate(10, 0).spin).toBe(86);
    expect(grip.rotate(10, 0).target).toBe('grip_r');
  });

  it('query의 모르는 값은 기본값이 된다', () => {
    const options = new LiveOptions('?mode=shadow&conn=disconnected&camera=toString');
    expect([options.mode, options.camera, options.online]).toEqual(['shadow', 'oblique', false]);
    expect([options.source, new LiveOptions('?source=sim').source]).toEqual(['real', 'sim']);
  });

  it('학습 요약은 실행 목록에서 계산하고 최근 실행이 앞이다', () => {
    const repository = new RunRepository([
      record({ id: 'old', startedAt: 1, steps: 100 }),
      record({ id: 'new', startedAt: 2, steps: 200, status: 'run', evals: [] }),
    ]);
    expect(repository.runs.map((run) => run.id)).toEqual(['new', 'old']);
    expect([repository.totalSteps, repository.passed, repository.count('done')]).toEqual([300, 1, 1]);
    expect(repository.active?.id).toBe('new');
    expect(repository.find('없음')?.id).toBe('new');
    expect(new RunRepository([]).find(null)).toBeUndefined();
  });

  it('목록은 10개씩 나누고 범위를 벗어난 쪽은 맞춘다', () => {
    const items = Array.from({ length: 23 }, (_, i) => i);
    expect(paginate(items, 1, 10)).toMatchObject({ page: 1, pageCount: 3, items: items.slice(0, 10) });
    expect(paginate(items, 9, 10)).toMatchObject({ page: 3, items: [20, 21, 22] });
    expect(paginate([], 1, 10)).toMatchObject({ page: 1, pageCount: 1, items: [] });
  });

  it('날짜는 년 월 일 시간이다', () => {
    expect(dateTime(new Date(2026, 11, 3, 9, 5).getTime() / 1000)).toBe('2026.12.03 09:05');
  });

  it('축의 끝값은 데이터에 가깝게 잡는다', () => {
    expect([niceMax(1.001472), niceMax(4.5), niceMax(60.000000000000004), niceMax(0)]).toEqual([1, 5, 60, 1]);
  });
});
