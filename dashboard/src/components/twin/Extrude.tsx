export interface Box {
  left: number;
  top: number;
  width: number;
  height: number;
}

/** 같은 모양을 높이만 바꿔 겹쳐 두께가 있는 것처럼 보이게 한다 (벽, 손잡이). */
export function Extrude({ box, kind, heights }: { box: Box; kind: 'wall' | 'handle'; heights: number[] }) {
  return (
    <div className={`g3d extrude ${kind}`} style={box}>
      {heights.map((z) => (
        <div key={z} className="layer" style={{ transform: `translateZ(${z}px)` }} />
      ))}
    </div>
  );
}
