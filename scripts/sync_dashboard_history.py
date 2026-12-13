"""학습 실행 기록(TensorBoard)을 보관 폴더에 복사하고, 대시보드가 읽는 history.json을 만든다.

    python scripts/sync_dashboard_history.py
    python scripts/sync_dashboard_history.py --runs runs --store ~/TwinTilt-history

- 보관 폴더(기본 ~/TwinTilt-history, 환경 변수 TWINTILT_HISTORY)에서는 아무것도 지우지 않는다.
  runs/를 지워도 기록이 남는다
  - logs/<id>/        원본 이벤트 파일, config*.yaml, git_rev*.txt (체크포인트는 복사하지 않는다)
  - summaries/<id>.json  그래프용 요약 (이벤트 파일이 바뀔 때만 다시 만든다)
  - history.json      대시보드가 읽는 파일
- 같은 폴더 이름으로 새로 학습하면 <id>~2처럼 따로 보관한다
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.util import tensor_util

from twintilt.rl.logger import CONFIG_FILE, Tags
from twintilt.sim.maze_model import REPO_ROOT

DEFAULT_STORE = Path(
    os.environ.get("TWINTILT_HISTORY", "~/TwinTilt-history")
).expanduser()
LOG_PATTERNS = ("events.out.tfevents.*", "config*.yaml", "git_rev*.txt")
CURVE_POINTS = 200
RUNNING_WITHIN_SEC = 120
SUMMARY_VERSION = 2
# 실행을 비교할 때 설정 변경으로 보지 않는 키
IGNORED_CONFIG_KEYS = {
    "algo",
    "env_version",
    "seed",
    "exp_id",
    "stage",
    "mappo.total_steps",
    "ppo.total_steps",
}


def _event_names(path: Path) -> set[str]:
    return {p.name for p in path.glob("events.out.tfevents.*")}


def _same_run(source: Path, archived: Path) -> bool:
    """보관한 것과 같은 학습 실행인지. 설정이 같고 이벤트 파일이 하나 이상 겹쳐야 한다."""
    if not archived.exists():
        return True
    old = archived / CONFIG_FILE
    if old.is_file() and old.read_bytes() != (source / CONFIG_FILE).read_bytes():
        return False
    kept = _event_names(archived)
    return not kept or bool(kept & _event_names(source))


def archive_runs(runs_root: Path, store: Path) -> dict[str, Path]:
    """runs_root의 로그를 보관 폴더에 복사한다. 반환: 보관 id → 원본 폴더."""
    sources: dict[str, Path] = {}
    for config in sorted(runs_root.rglob(CONFIG_FILE)):
        source = config.parent
        base = source.relative_to(runs_root).as_posix()
        run_id, n = base, 1
        while not _same_run(source, store / "logs" / run_id):
            n += 1
            run_id = f"{base}~{n}"
        target = store / "logs" / run_id
        target.mkdir(parents=True, exist_ok=True)
        for pattern in LOG_PATTERNS:
            for file in source.glob(pattern):
                copy = target / file.name
                # 더 짧아진 원본으로 보관본을 덮지 않는다
                if not copy.exists() or file.stat().st_size > copy.stat().st_size:
                    shutil.copy2(file, copy)
        sources[run_id] = source
    return sources


def _scalars(run_dir: Path) -> tuple[dict[str, list[tuple[int, float, float]]], float]:
    """이벤트 파일을 한 번씩 읽는다. 반환: (태그 → (step, 값, 시각) 목록, 기록 시간[s]).

    이어 학습한 파일이 앞 파일과 step이 겹치면 뒤 파일의 값을 쓴다. 기록 시간은
    파일마다의 시간을 더해 이어 학습 사이의 쉬는 시간을 뺀다.
    """
    files = []
    for file in run_dir.glob("events.out.tfevents.*"):
        events = EventAccumulator(str(file), size_guidance={"tensors": 0})
        events.Reload()
        scalars = {
            tag: [
                (e.step, float(tensor_util.make_ndarray(e.tensor_proto)), e.wall_time)
                for e in events.Tensors(tag)
            ]
            for tag in events.Tags()["tensors"]
        }
        times = [t for points in scalars.values() for _, _, t in points]
        if times:
            files.append((min(times), max(times), scalars))

    merged: dict[str, list[tuple[int, float, float]]] = {}
    for _, _, scalars in sorted(files, key=lambda item: item[0]):
        for tag, points in scalars.items():
            kept = [p for p in merged.get(tag, []) if p[0] < points[0][0]]
            merged[tag] = kept + points
    return merged, sum(end - start for start, end, _ in files)


def _downsample(
    points: list[tuple[int, float, float]], count: int = CURVE_POINTS
) -> list[tuple[int, float]]:
    """step 구간마다 마지막 값을 남긴다."""
    if not points:
        return []
    last_step = max(points[-1][0], 1)
    buckets: dict[int, tuple[int, float]] = {}
    for step, value, _ in points:
        buckets[min(step * count // last_step, count - 1)] = (step, value)
    return [buckets[key] for key in sorted(buckets)]


def _flatten(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat


def summarize(run_id: str, run_dir: Path) -> dict[str, Any]:
    """보관한 실행 하나를 그래프에 필요한 값으로 줄인다."""
    config = yaml.safe_load((run_dir / CONFIG_FILE).read_text(encoding="utf-8"))
    scalars, duration_sec = _scalars(run_dir)
    step_sec = config.get("env", {}).get("control_period_sec", 0.05)
    success = scalars.get(Tags.TRAIN_SUCCESS_RATE, [])
    length = dict(_downsample(scalars.get(Tags.TRAIN_EPISODE_LENGTH, [])))
    eval_time = {s: v for s, v, _ in scalars.get(Tags.EVAL_MEAN_TIME_SEC, [])}
    evals = [
        {"step": s, "success": v, "timeSec": eval_time.get(s)}
        for s, v, _ in scalars.get(Tags.EVAL_SUCCESS_RATE, [])
    ]
    every = [point for points in scalars.values() for point in points]
    revisions = sorted(run_dir.glob("git_rev*.txt"))
    algo = config.get("algo") or ("mappo" if "mappo" in config else "ppo")
    algo_config = config.get(algo, {})
    stage = scalars.get(Tags.CURRICULUM_STAGE)
    parts = run_id.split("/")
    return {
        "id": run_id,
        "name": parts[-1],
        "group": parts[0] if parts[0] not in ("mappo", "ppo") else "기본",
        "algo": algo,
        "seed": config.get("seed"),
        "stage": int(stage[-1][1]) if stage else config.get("stage"),
        "envVersion": config.get("env_version"),
        "startedAt": min((t for _, _, t in every), default=None),
        "durationSec": duration_sec,
        "steps": max((s for s, _, _ in every), default=0),
        "totalSteps": algo_config.get("total_steps"),
        "success": success[-1][1] if success else None,
        "lengthSec": length[max(length)] * step_sec if length else None,
        "curve": [
            [s, v, length[s] * step_sec] for s, v in _downsample(success) if s in length
        ],
        "evals": evals,
        "smoothCoef": config.get("reward", {}).get("smooth_coef"),
        "gitRev": revisions[0].read_text().strip() if revisions else None,
        "config": {
            k: v for k, v in _flatten(config).items() if k not in IGNORED_CONFIG_KEYS
        },
    }


def _cached_summary(run_id: str, store: Path) -> dict[str, Any]:
    run_dir = store / "logs" / run_id
    signature = [SUMMARY_VERSION] + sorted(
        [f.name, f.stat().st_size] for f in run_dir.iterdir()
    )
    cache = store / "summaries" / f"{run_id}.json"
    if cache.is_file():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved["signature"] == signature:
            return saved["summary"]
    summary = summarize(run_id, run_dir)
    _write_json(cache, {"signature": signature, "summary": summary})
    return summary


def _write_json(path: Path, data: Any) -> None:
    """읽는 쪽이 반쯤 쓴 파일을 보지 않게 임시 파일을 만든 뒤 바꾼다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    temp.replace(path)


def _status(summary: dict[str, Any], source: Path | None) -> str:
    if source is not None:
        newest = max(
            (f.stat().st_mtime for f in source.glob("events.out.tfevents.*")), default=0
        )
        total = summary["totalSteps"]
        if time.time() - newest < RUNNING_WITHIN_SEC and (
            not total or summary["steps"] < total
        ):
            return "run"
    total = summary["totalSteps"]
    return "done" if total and summary["steps"] >= total else "stop"


def config_changes(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """시작 순서대로, 어떤 설정 값이 처음 쓰인 실행.

    실행마다 config.yaml에 담는 항목이 달라서, 없는 항목은 바뀐 것으로 보지 않는다.
    실험 덮어쓰기(experiment_override.*)는 처음 나타난 것도 남긴다.
    """
    changes: list[dict[str, Any]] = []
    seen: dict[str, list[Any]] = {}
    for i, run in enumerate(runs):
        found = []
        for key, value in sorted(run["config"].items()):
            values = seen.setdefault(key, [])
            if value in values:
                continue
            if values:
                found.append(f"{key} {values[0]} → {value}")
            elif i and key.startswith("experiment_override."):
                found.append(f"{key} = {value}")
            values.append(value)
        if found:
            changes.append(
                {
                    "startedAt": run["startedAt"],
                    "name": run["name"],
                    "detail": ", ".join(found),
                }
            )
    return changes


def sync(runs_root: Path, store: Path) -> dict[str, Any]:
    """보관하고 history.json을 다시 쓴다."""
    sources = archive_runs(runs_root, store) if runs_root.is_dir() else {}
    logs = store / "logs"
    ids = sorted(p.parent.relative_to(logs).as_posix() for p in logs.rglob(CONFIG_FILE))
    runs = []
    for run_id in ids:
        summary = _cached_summary(run_id, store)
        runs.append({**summary, "status": _status(summary, sources.get(run_id))})
    runs.sort(key=lambda run: run["startedAt"] or 0)
    changes = config_changes(runs)
    history = {
        "generatedAt": time.time(),
        "runs": [{k: v for k, v in run.items() if k != "config"} for run in runs],
        "changes": changes,
    }
    _write_json(store / "history.json", history)
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    args = parser.parse_args()
    history = sync(args.runs, args.store.expanduser())
    print(f"실행 {len(history['runs'])}건 → {args.store.expanduser() / 'history.json'}")


if __name__ == "__main__":
    main()
