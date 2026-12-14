import type { ArmPose } from '../../domain/ArmKinematics';
import type { Side } from '../../domain/types';

const box = (left: number, top: number, width: number, height: number) => ({ left, top, width, height });

/** 서로 직각인 판 두 장으로 만든 링크. */
function Link({ kind, ...rect }: { kind: string; left: number; top: number; width: number; height: number }) {
  return (
    <>
      <div className={`abs link ${kind}`} style={rect} />
      <div className={`abs link ${kind} side`} style={rect} />
    </>
  );
}

/** 관절 원판 두 개. */
function Joint({ size, left, tops }: { size: number; left: number; tops: [number, number] }) {
  return (
    <>
      {tops.map((top) => (
        <div key={top} className="abs joint" style={box(left, top, size, size)} />
      ))}
    </>
  );
}

/** FR5 한 대 (어깨 → 팔꿈치 → 손목 → 그리퍼). */
export function ArmView({ side, pose }: { side: Side; pose: ArmPose }) {
  const right = side === 'R';
  const root = {
    left: right ? 640 : -200,
    top: 220,
    transform: `translateZ(-180px)${right ? ' rotateZ(180deg)' : ''}`,
  };
  return (
    <div className="node" style={root}>
      <div className="abs base" style={box(-50, -50, 100, 100)} />
      <div className="node" style={{ transform: 'rotateY(-90deg)' }}>
        <Link kind="column" left={-10} top={-24} width={130} height={48} />
      </div>
      <div className="node" style={{ transform: `translateZ(110px) rotateY(${-pose.shoulder}deg)` }}>
        <Joint size={48} left={-24} tops={[-43, -5]} />
        <Link kind="arm" left={-17} top={-17} width={204} height={34} />
        <div className="node" style={{ transform: `translateX(170px) rotateY(${-pose.elbow}deg)` }}>
          <Joint size={44} left={-22} tops={[-41, -3]} />
          <Link kind="arm" left={-17} top={-17} width={184} height={34} />
          <div className="node" style={{ transform: `translateX(150px) rotateY(${-pose.wrist}deg)` }}>
            <Joint size={32} left={-16} tops={[-30, -2]} />
            <Link kind="hand" left={-12} top={-12} width={52} height={24} />
            <Link kind="finger" left={40} top={-14} width={16} height={6} />
            <Link kind="finger" left={40} top={8} width={16} height={6} />
          </div>
        </div>
      </div>
    </div>
  );
}
