import { useCallback, useRef, useState, type PointerEvent } from 'react';
import { OrbitCamera, type CameraKey } from '../domain/OrbitCamera';

/** 시점 상태와, 그것을 바꾸는 버튼·드래그·휠 처리. */
export function useOrbitCamera(initial: CameraKey) {
  const [camera, setCamera] = useState(() => OrbitCamera.preset(initial));
  const [dragging, setDragging] = useState(false);
  const last = useRef<{ x: number; y: number } | null>(null);
  const cleanup = useRef<() => void>();

  const select = (key: CameraKey) => setCamera(OrbitCamera.preset(key));

  const end = () => {
    last.current = null;
    setDragging(false);
  };

  // React의 onWheel은 passive라 preventDefault가 안 되므로 직접 건다
  const ref = useCallback((node: HTMLElement | null) => {
    cleanup.current?.();
    if (!node) return;
    const onWheel = (event: WheelEvent) =>
      setCamera((current) => {
        if (current.free) event.preventDefault();
        return current.scale(event.deltaY);
      });
    node.addEventListener('wheel', onWheel, { passive: false });
    cleanup.current = () => node.removeEventListener('wheel', onWheel);
  }, []);

  const stageProps = {
    ref,
    onPointerDown: (event: PointerEvent<HTMLElement>) => {
      if (!camera.free) return;
      last.current = { x: event.clientX, y: event.clientY };
      event.currentTarget.setPointerCapture(event.pointerId);
      setDragging(true);
    },
    onPointerMove: (event: PointerEvent) => {
      const previous = last.current;
      if (!previous) return;
      last.current = { x: event.clientX, y: event.clientY };
      const dx = event.clientX - previous.x;
      const dy = event.clientY - previous.y;
      setCamera((current) => current.rotate(dx, dy));
    },
    onPointerUp: end,
    onPointerCancel: end,
  };

  return { camera, dragging, select, stageProps };
}
