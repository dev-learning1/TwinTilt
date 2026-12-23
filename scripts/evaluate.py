#!/usr/bin/env python3
"""자동 평가 (계획서 기능 19): 학습한 정책을 단계별로 100회씩 돌려 README 평가 지표를 잰다.

PPO·MAPPO 실행 폴더를 받아 1~4단계(벽 없는 판, L자, 실제 미로, 안 본 무작위 미로)에서 결정적
행동으로 평가하고, 실험(algo/exp_id)마다 시드를 묶은 표를 출력한다. 두 방식은 같은 출발 위치·
같은 미로로 평가된다 (twintilt.rl.evaluation).

예:
    python scripts/evaluate.py --exp ppo-curriculum mappo-curriculum          # runs/에서 찾기
    python scripts/evaluate.py runs/ppo/env-v2/ppo-curriculum_s0 --stages 1 3
    python scripts/evaluate.py --exp ppo-curriculum --out docs/tests/data/G-1_result.json
    python scripts/evaluate.py --onnx runs/ppo/env-v2/ppo-curriculum-dr_s0/checkpoints/best.onnx

--onnx는 체크포인트 대신 내보낸 ONNX 파일(scripts/export_onnx.py)을 평가한다. 실제 로봇에 넣을 바로 그
파일을 확인하는 용도다. 환경 설정은 그 정책의 실행 폴더에서 읽는다: 실행 폴더를 주지 않으면 ONNX
메타데이터의 실행 ID로 --root 아래에서 찾는다. ENV_VERSION·알고리즘·랜덤화 설정이 실행과 다르면 거부한다.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

from twintilt.envs import ENV_VERSION
from twintilt.envs.randomize import RANDOMIZE_YAML, load_randomize_config
from twintilt.rl.evaluation import (
    EPISODES,
    RUN_RANDOMIZE,
    SEED,
    STAGES,
    StageResult,
    aggregate,
    evaluate_run,
)
from twintilt.rl.export import META_PREFIX, read_metadata
from twintilt.rl.history import Run, find_runs, load_run
from twintilt.rl.logger import git_revision
from twintilt.sim.maze_model import REPO_ROOT

STAGE_NAMES = {
    1: "1 벽 없는 판",
    2: "2 L자",
    3: "3 실제 미로",
    4: "4 안 본 무작위 미로",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*", type=Path, help="실행 폴더")
    parser.add_argument(
        "--exp",
        nargs="+",
        default=[],
        help=f"실험 ID. --root 아래 env-v{ENV_VERSION}의 모든 시드를 평가한다",
    )
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--stages", nargs="+", type=int, default=list(STAGES))
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--checkpoint", default="best", help="확장자 뺀 이름: best, last, step_<N>"
    )
    parser.add_argument(
        "--onnx",
        type=Path,
        help="체크포인트 대신 이 ONNX 정책을 평가한다 (실행 폴더는 하나만, 없으면 메타데이터로 찾음)",
    )
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--randomize",
        nargs="?",
        const=RANDOMIZE_YAML,
        default=None,
        type=Path,
        metavar="YAML",
        help="실행이 학습한 조건 대신 이 도메인 랜덤화를 켜고 평가한다 (경로를 안 주면 configs/randomize.yaml)",
    )
    group.add_argument(
        "--no-randomize",
        action="store_true",
        help="실행이 랜덤화로 학습했어도 끄고 평가한다. 둘 다 안 주면 실행이 학습한 조건으로 평가한다",
    )
    parser.add_argument(
        "--out", type=Path, help="결과 json (에피소드별 기록 포함). 없으면 표만 출력"
    )
    args = parser.parse_args()
    if args.onnx is not None:
        if not args.onnx.exists():
            parser.error(f"ONNX 파일이 없습니다: {args.onnx}")
        if args.exp or len(args.runs) > 1:
            parser.error("--onnx에는 실행 폴더를 하나만 줄 수 있습니다 (--exp 없이)")
    elif not args.runs and not args.exp:
        parser.error("실행 폴더나 --exp를 주세요")
    unknown = set(args.stages) - set(STAGES)
    if unknown:
        parser.error(f"단계는 {STAGES} 중에서: {sorted(unknown)}")
    return args


def onnx_run(args: argparse.Namespace) -> Run:
    """--onnx 정책의 실행 폴더: 준 폴더, 없으면 메타데이터의 실행 ID로 --root 아래에서."""
    if args.runs:
        return load_run(args.runs[0])
    run_id = read_metadata(args.onnx).get(f"{META_PREFIX}run_id")
    if run_id is None:
        sys.exit(f"{args.onnx}에 실행 ID가 없습니다. 실행 폴더를 같이 주세요")
    path = args.root / run_id
    if not path.is_dir():
        sys.exit(f"ONNX의 실행 폴더가 없습니다: {path}. 실행 폴더를 같이 주세요")
    return load_run(path)


def select_runs(args: argparse.Namespace) -> list[Run]:
    if args.onnx is not None:
        return [onnx_run(args)]
    runs = [load_run(path) for path in args.runs]
    if args.exp:
        found = [
            r
            for r in find_runs(args.root)
            if r.exp_id in args.exp and r.env_version == ENV_VERSION
        ]
        missing = set(args.exp) - {r.exp_id for r in found}
        if missing:
            sys.exit(
                f"{args.root}에서 env-v{ENV_VERSION} 실행을 못 찾음: {sorted(missing)}"
            )
        runs += found
    unique = {r.path.resolve(): r for r in runs}
    return sorted(unique.values(), key=lambda r: (r.algo, r.exp_id, r.seed))


def _init_worker() -> None:
    import torch

    torch.set_num_threads(1)  # 프로세스마다 한 코어


def _evaluate(path: Path, stage: int, args: argparse.Namespace) -> StageResult:
    run = load_run(path)
    if args.no_randomize:
        randomize = None
    elif args.randomize is not None:
        randomize = load_randomize_config(args.randomize)
    else:
        randomize = RUN_RANDOMIZE  # 실행이 학습한 조건
    return evaluate_run(
        run, [stage], args.episodes, args.seed, args.checkpoint, randomize, args.onnx
    )[stage]


def run_all(
    runs: list[Run], args: argparse.Namespace
) -> dict[str, dict[int, StageResult]]:
    jobs = [(run, stage) for run in runs for stage in args.stages]
    results: dict[str, dict[int, StageResult]] = defaultdict(dict)
    with ProcessPoolExecutor(
        max_workers=max(1, min(args.jobs, len(jobs))), initializer=_init_worker
    ) as pool:
        futures = {
            pool.submit(_evaluate, run.path, stage, args): (run, stage)
            for run, stage in jobs
        }
        for future, (run, stage) in futures.items():
            results[run.run_id][stage] = future.result()
            print(f"  {run.run_id} {stage}단계 끝", file=sys.stderr, flush=True)
    return results


# ── 출력 ──────────────────────────────────────────────────────


def percent_range(stat: dict) -> str:
    if stat["mean"] is None:
        return "-"
    text = f"{stat['mean'] * 100:.1f}%"
    if stat["min"] != stat["max"]:
        text += f" ({stat['min'] * 100:.0f}~{stat['max'] * 100:.0f})"
    return text


def number(stat: dict, digits: int = 2) -> str:
    return "-" if stat["mean"] is None else f"{stat['mean']:.{digits}f}"


def total(stat: dict) -> str:
    return str(int(sum(v for v in stat["seeds"] if v is not None)))


def markdown_table(stages: dict[int, dict]) -> str:
    """단계 → aggregate 결과. 값은 시드 평균, 괄호는 시드 최소~최대."""
    lines = [
        (
            "| 단계 | 성공률 | 도달 시간 [s] | 기울기 변화 [°/스텝] | 첫 진입에 성공 "
            "| 첫 진입 속도 중앙값 [m/s] | 시간 초과 |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for stage, stat in sorted(stages.items()):
        lines.append(
            f"| {STAGE_NAMES[stage]} | {percent_range(stat['success_rate'])} "
            f"| {number(stat['mean_time_sec'])} | {number(stat['tilt_change_mean_deg'])} "
            f"| {percent_range(stat['first_entry_success_rate'])} "
            f"| {number(stat['first_entry_speed_median_mps'])} "
            f"| {total(stat['timeouts'])} |"
        )
    return "\n".join(lines)


def randomize_label(args: argparse.Namespace) -> str:
    if args.no_randomize:
        return "끔"
    if args.randomize is not None:
        return f"켬 ({args.randomize})"
    return "실행의 학습 조건"


def policy_label(args: argparse.Namespace) -> str:
    return (
        f"ONNX {args.onnx}"
        if args.onnx is not None
        else f"체크포인트 {args.checkpoint}"
    )


def main() -> None:
    args = parse_args()
    runs = select_runs(args)
    print(
        f"{len(runs)}개 실행 × {len(args.stages)}단계 × {args.episodes}회, "
        f"seed {args.seed}, {policy_label(args)}, 랜덤화 {randomize_label(args)}",
        file=sys.stderr,
    )
    results = run_all(runs, args)

    groups: dict[str, list[Run]] = defaultdict(list)
    for run in runs:
        groups[f"{run.algo}/{run.exp_id}"].append(run)
    grouped = {
        name: {
            stage: aggregate([results[r.run_id][stage].summary() for r in members])
            for stage in args.stages
        }
        for name, members in groups.items()
    }
    for name, stages in grouped.items():
        seeds = ", ".join(str(r.seed) for r in groups[name])
        print(f"\n### {name} (env-v{ENV_VERSION}, 시드 {seeds})\n")
        print(markdown_table(stages))

    if args.out:
        data = {
            "created": datetime.now().isoformat(timespec="seconds"),
            "git_rev": git_revision(),
            "env_version": ENV_VERSION,
            "episodes": args.episodes,
            "seed": args.seed,
            "checkpoint": str(args.onnx) if args.onnx is not None else args.checkpoint,
            "randomize": randomize_label(args),
            "groups": {
                name: {str(stage): stat for stage, stat in stages.items()}
                for name, stages in grouped.items()
            },
            "runs": {
                run.run_id: {
                    "algo": run.algo,
                    "exp_id": run.exp_id,
                    "seed": run.seed,
                    "git_rev": run.git_rev,
                    "stages": {
                        str(stage): results[run.run_id][stage].to_dict()
                        for stage in args.stages
                    },
                }
                for run in runs
            },
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\n{args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
