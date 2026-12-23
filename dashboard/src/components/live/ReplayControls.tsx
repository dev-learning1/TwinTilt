import { groupByRun, outcomeLabel, type ReplayEpisode, type ReplayState } from '../../domain/replay';
import { Panel } from '../Panel';

interface ReplayControlsProps {
  episodes: ReplayEpisode[];
  state: ReplayState;
  /** 브리지의 /control에 보낼 값 */
  onControl: (query: Record<string, string>) => void;
}

/** 볼 판을 고르고, 재생·일시정지하고, 시각을 옮긴다. */
export function ReplayControls({ episodes, state: { t, run, replay }, onControl }: ReplayControlsProps) {
  const runs = groupByRun(episodes);
  const inRun = runs.get(run) ?? [];
  const select = (episode?: ReplayEpisode) => episode && onControl({ episode: episode.key });
  return (
    <Panel label="기록 재생 조작">
      <div className="replay-row">
        <label className="replay-run">
          <span className="muted small">실행</span>
          <select value={run} onChange={(event) => select(runs.get(event.target.value)?.[0])}>
            {[...runs].map(([name, list]) => (
              <option key={name} value={name}>
                {name} · 성공 {list.filter((episode) => episode.success).length}/{list.length}판
              </option>
            ))}
          </select>
        </label>
        <div className="replay-episodes" role="group" aria-label="판">
          {inRun.map((episode) => (
            <button
              key={episode.key}
              type="button"
              className={`episode${episode.success ? '' : ' failed'}`}
              aria-pressed={episode.key === replay.key}
              title={`${episode.number}판 · ${outcomeLabel(episode)} · ${episode.duration.toFixed(1)}초`}
              onClick={() => select(episode)}
            >
              {episode.number}
              {!episode.success && <span className="small"> 실패</span>}
            </button>
          ))}
        </div>
      </div>
      <div className="replay-row">
        <button type="button" className="play" onClick={() => onControl({ paused: replay.paused ? '0' : '1' })}>
          {replay.paused ? '재생' : '일시정지'}
        </button>
        <input
          type="range"
          aria-label="재생 위치"
          min={0}
          max={replay.end}
          step={0.05}
          value={t}
          onChange={(event) => onControl({ t: event.target.value })}
        />
        <span className="mono">{t.toFixed(1)} / {replay.end.toFixed(1)} s</span>
      </div>
    </Panel>
  );
}
