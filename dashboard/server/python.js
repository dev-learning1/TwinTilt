// 서버 플러그인이 저장소의 Python 스크립트를 부를 때 쓰는 값.
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

export const repo = fileURLToPath(new URL('../../', import.meta.url));
const venvPython = `${repo}.venv/bin/python`;
export const python = existsSync(venvPython) ? venvPython : 'python3';
/** ROS를 source한 셸의 PYTHONPATH가 섞이지 않게 비운다. */
export const pythonEnv = { ...process.env, PYTHONPATH: '' };
