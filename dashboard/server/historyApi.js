// 개발·미리보기 서버에 /api/history를 붙인다.
// 요청이 올 때마다 scripts/sync_dashboard_history.py로 새 기록을 보관한 뒤 history.json을 돌려준다.
import { execFile } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { homedir } from 'node:os';
import { repo, python, pythonEnv } from './python.js';

const script = `${repo}scripts/sync_dashboard_history.py`;
const store = process.env.TWINTILT_HISTORY ?? `${homedir()}/TwinTilt-history`;

let running = null;

/** 동시에 온 요청은 같은 실행을 함께 기다린다. 실패하면 오류 글자, 성공하면 null. */
function sync() {
  running ??= new Promise((resolve) => {
    execFile(
      python,
      [script, '--store', store],
      { env: pythonEnv, timeout: 600_000 },
      (error, _stdout, stderr) => resolve(error ? stderr.trim().split('\n').pop() || error.message : null),
    );
  }).finally(() => {
    running = null;
  });
  return running;
}

async function handle(_request, response) {
  const error = await sync();
  if (error) console.error(`[history] ${error}`);
  try {
    const data = JSON.parse(await readFile(`${store}/history.json`, 'utf8'));
    response.setHeader('Content-Type', 'application/json; charset=utf-8');
    response.end(JSON.stringify({ ...data, error }));
  } catch {
    response.statusCode = 500;
    response.end(error ?? 'history.json이 없습니다');
  }
}

export default function historyApi() {
  const attach = (server) => {
    server.middlewares.use('/api/history', handle);
  };
  return { name: 'twintilt-history-api', configureServer: attach, configurePreviewServer: attach };
}
