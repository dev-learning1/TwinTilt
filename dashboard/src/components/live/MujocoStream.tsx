import { MUJOCO_URL } from '../../domain/mujoco';

/** 브리지의 MJPEG 영상. 연결된 동안만 그려서, 브리지가 다시 떠도 새로 받는다. */
export function MujocoStream({ name, alt, online, instance }: { name: 'view' | 'top'; alt: string; online: boolean; instance: number }) {
  return online ? <img className="stream" src={`${MUJOCO_URL}/${name}.mjpg?v=${instance}`} alt={alt} draggable={false} /> : null;
}
