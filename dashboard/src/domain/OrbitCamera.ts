import { clamp } from '../format';
import type { Tilt } from './types';

export const CAMERA_PRESETS = {
  top: { label: '위에서', hint: 'MJCF top 카메라와 같은 시점', tilt: 0, spin: 0 },
  oblique: { label: '비스듬히', hint: '비스듬히 보기 프리셋', tilt: 52, spin: -28 },
  free: { label: '자유 회전', hint: '드래그로 회전 · 휠로 확대', tilt: 62, spin: 34 },
};

/** 그리퍼를 바깥쪽 옆에서 크게 보는 시점. 손가락은 한쪽에 2.5 mm만 움직여 멀리서는 보이지 않는다. */
export const GRIP_PRESETS = {
  gripL: { label: '왼쪽 그리퍼', hint: '드래그로 회전 · 휠로 확대', tilt: 82, spin: -90 },
  gripR: { label: '오른쪽 그리퍼', hint: '드래그로 회전 · 휠로 확대', tilt: 82, spin: 90 },
};

export const LIVE_PRESETS = { ...CAMERA_PRESETS, ...GRIP_PRESETS };

export type CameraKey = keyof typeof LIVE_PRESETS;

/** MuJoCo 카메라가 보는 곳 (scripts/mujoco_bridge.py의 /camera target). */
export type CameraTarget = 'board' | 'grip_l' | 'grip_r';

/** 3D 화면의 시점 (불변 값). free와 그리퍼 프리셋에서만 드래그·휠로 바뀐다. */
export class OrbitCamera {
  static readonly BASE_ZOOM = 0.78;

  private constructor(
    readonly key: CameraKey,
    readonly tilt: number,
    readonly spin: number,
    readonly zoom: number,
  ) {}

  static preset(key: CameraKey) {
    const { tilt, spin } = LIVE_PRESETS[key];
    return new OrbitCamera(key, tilt, spin, OrbitCamera.BASE_ZOOM);
  }

  get free() {
    return this.key === 'free' || this.target !== 'board';
  }

  get target(): CameraTarget {
    if (this.key === 'gripL') return 'grip_l';
    return this.key === 'gripR' ? 'grip_r' : 'board';
  }

  get hint() {
    return LIVE_PRESETS[this.key].hint;
  }

  rotate(dx: number, dy: number) {
    if (!this.free) return this;
    return new OrbitCamera(this.key, clamp(this.tilt - dy * 0.4, 0, 85), this.spin - dx * 0.4, this.zoom);
  }

  scale(wheelDelta: number) {
    if (!this.free) return this;
    const zoom = clamp(this.zoom * Math.exp(-wheelDelta * 0.001), 0.4, 1.6);
    return new OrbitCamera(this.key, this.tilt, this.spin, zoom);
  }

  get worldTransform() {
    const z = this.zoom;
    return `scale3d(${z}, ${z}, ${z}) rotateX(${this.tilt}deg) rotateZ(${this.spin}deg)`;
  }

  /** 공처럼 항상 화면을 마주 봐야 하는 요소에 거는 역회전. */
  billboardTransform({ pitch, roll }: Tilt) {
    return `rotateX(${-roll}deg) rotateY(${-pitch}deg) rotateZ(${-this.spin}deg) rotateX(${-this.tilt}deg)`;
  }
}
