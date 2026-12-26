// 개발·미리보기 서버에 /api/live(실물의 지금 상태), /api/replay(실물 기록), /api/mujoco(정책 시뮬레이션)를 붙인다.
// 처음 요청이 오면 scripts/mujoco_bridge.py를 띄우고 그 응답(영상·상태)을 그대로 넘긴다. 셋은 따로 뜬다.
import { spawn } from 'node:child_process';
import { request as httpRequest } from 'node:http';
import { createInterface } from 'node:readline';
import { repo, python, pythonEnv } from './python.js';

function createBridge(args) {
  let bridge = null;

  /** 브리지를 한 번만 띄운다. 반환: { child, port: Promise<number> } */
  function start() {
    if (bridge) return bridge;
    // 표준 입력을 파이프로 두면 이 서버가 죽을 때 브리지도 끝난다
    const child = spawn(python, [`${repo}scripts/mujoco_bridge.py`, '--port', '0', '--exit-with-stdin', ...args], {
      env: pythonEnv,
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    let lastError = '';
    createInterface({ input: child.stderr }).on('line', (line) => {
      if (line.trim()) lastError = line.trim();
    });
    const port = new Promise((resolve, reject) => {
      createInterface({ input: child.stdout }).on('line', (line) => {
        const match = /^PORT (\d+)/.exec(line);
        if (match) resolve(Number(match[1]));
      });
      child.on('error', reject);
      child.on('exit', () => {
        bridge = null; // 다음 요청에서 다시 띄운다
        console.error(`[mujoco] 브리지가 끝났습니다: ${lastError}`);
        reject(new Error(lastError || '브리지가 끝났습니다'));
      });
    });
    port.catch(() => {});
    bridge = { child, port };
    return bridge;
  }

  function stop() {
    bridge?.child.kill();
    bridge = null;
  }

  async function handle(request, response) {
    const fail = (message) => {
      if (response.headersSent) return response.destroy();
      response.statusCode = 502;
      response.end(message);
    };
    try {
      const port = await start().port;
      const upstream = httpRequest({ host: '127.0.0.1', port, path: request.url }, (result) => {
        response.writeHead(result.statusCode ?? 502, result.headers);
        result.pipe(response);
      });
      upstream.on('error', (error) => fail(error.message));
      response.on('close', () => upstream.destroy());
      upstream.end();
    } catch (error) {
      fail(error.message);
    }
  }

  return { handle, stop };
}

const BRIDGES = {
  '/api/live': createBridge(['--live']),
  '/api/mujoco': createBridge([]),
  '/api/replay': createBridge(['--replay', `${repo}captures/run_real`]),
};

export default function mujocoApi() {
  const attach = (server) => {
    for (const [path, { handle, stop }] of Object.entries(BRIDGES)) {
      server.middlewares.use(path, handle);
      server.httpServer?.on('close', stop);
    }
  };
  return { name: 'twintilt-mujoco-api', configureServer: attach, configurePreviewServer: attach };
}
