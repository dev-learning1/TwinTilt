#!/usr/bin/env python3
"""학습한 정책(PPO .zip, MAPPO .pt)을 ONNX로 내보낸다 (계획서 기능 18, CONVENTIONS.md 1.4절).

실제 로봇의 run_real이 읽는 파일이다. 입력 obs (B, 11), 출력 action (B, 4) ∈ [-1, 1].
ENV_VERSION·랜덤화 설정은 체크포인트에서 ONNX 메타데이터로 옮긴다. 내보낸 뒤 무작위 관측에서
ONNX Runtime과 PyTorch 행동이 같은지 확인하고, 다르면 실패한다.

예:
    python scripts/export_onnx.py runs/ppo/env-v2/ppo-curriculum-dr_s0           # best → checkpoints/best.onnx
    python scripts/export_onnx.py runs/ppo/env-v2/ppo-curriculum-dr_s0 --checkpoint last
    python scripts/export_onnx.py path/to/best.pt --out policy.onnx

ONNX 파일은 git에 넣지 않는다. 관문·최종 정책은 GitHub Release에 첨부한다 (CONVENTIONS.md 6절).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from twintilt.envs.env_single import OBS_DIM
from twintilt.rl.evaluation import checkpoint_path
from twintilt.rl.export import (
    META_PREFIX,
    PARITY_ATOL,
    check_parity,
    export_onnx,
    load_policy,
    read_metadata,
)
from twintilt.rl.history import load_run
from twintilt.rl.logger import git_revision

PARITY_SAMPLES = 1000
PARITY_SEED = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "source", type=Path, help="실행 폴더 또는 체크포인트 파일(.zip, .pt)"
    )
    parser.add_argument(
        "--checkpoint",
        default="best",
        help="실행 폴더일 때 체크포인트 이름 (best, last, step_<N>)",
    )
    parser.add_argument("--out", type=Path, help="없으면 체크포인트 옆 <이름>.onnx")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    extra = {f"{META_PREFIX}exporter_git_rev": git_revision()}
    if args.source.is_dir():
        run = load_run(args.source)
        checkpoint = checkpoint_path(run, args.checkpoint)
        extra |= {
            f"{META_PREFIX}run_id": run.run_id,
            f"{META_PREFIX}exp_id": run.exp_id,
            f"{META_PREFIX}train_git_rev": run.git_rev,
        }
    else:
        checkpoint = args.source
    if not checkpoint.exists():
        print(f"체크포인트가 없습니다: {checkpoint}", file=sys.stderr)
        return 1

    policy = load_policy(checkpoint)
    out = export_onnx(policy, args.out or checkpoint.with_suffix(".onnx"), extra)

    # 관측은 정규화돼 대부분 [-1, 1] 안이다 (obs_spec 3절). 범위 밖 값도 조금 섞는다
    obs = np.random.default_rng(PARITY_SEED).uniform(
        -1.5, 1.5, (PARITY_SAMPLES, OBS_DIM)
    )
    diff = check_parity(policy, out, obs.astype(np.float32))

    meta = read_metadata(out)
    print(out)
    print(
        f"  알고리즘 {meta[META_PREFIX + 'algo']}, ENV_VERSION {meta[META_PREFIX + 'env_version']}"
    )
    print(f"  랜덤화 {'끔' if meta[META_PREFIX + 'randomize'] == 'null' else '켬'}")
    print(
        f"  ONNX vs PyTorch 최대 차이 {diff:.2g} (허용 {PARITY_ATOL:g}, 관측 {PARITY_SAMPLES}개)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
