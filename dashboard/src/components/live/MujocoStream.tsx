interface MujocoStreamProps {
  /** 브리지 주소 */
  url: string;
  name: 'view' | 'top' | 'real';
  alt: string;
  online: boolean;
  instance: number;
}

/** 브리지의 MJPEG 영상. 연결된 동안만 그려서, 브리지가 다시 떠도 새로 받는다. */
export function MujocoStream({ url, name, alt, online, instance }: MujocoStreamProps) {
  return online ? <img className="stream" src={`${url}/${name}.mjpg?v=${instance}`} alt={alt} draggable={false} /> : null;
}
