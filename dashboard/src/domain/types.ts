export interface Point {
  x: number;
  y: number;
}

export interface Tilt {
  /** deg */
  pitch: number;
  /** deg */
  roll: number;
}

/** 화면 한 장에 필요한 상태. 위치는 판 좌표 mm, 속도는 mm/s */
export interface TwinFrame extends Tilt {
  t: number;
  ball: Point;
  velocity: Point;
  simBall: Point;
  episodeTime: number;
}

/** 라이브 화면의 데이터 소스. replay·ros2 소스는 이 인터페이스를 구현한다. */
export interface TwinSource {
  frame(t: number): TwinFrame;
  /** t까지의 최근 기울기, 오래된 것부터 */
  tiltHistory(t: number): Tilt[];
}

export type Side = 'L' | 'R';

/** 글자·선 색을 고르는 이름. CSS 클래스와 같다. */
export type Tone = 'accent' | 'violet' | 'ok' | 'warn' | 'error' | 'plain' | 'ink';
