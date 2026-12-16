#!/usr/bin/env python3
"""C++ 정책 실행(OnnxPolicy) 시험용 작은 ONNX 정책과 정답 행동을 만든다.

core/tests/test_onnx_policy.cpp가 tests/data/policy/를 읽는다. 실제 학습 정책은 크고 리포에 넣지
않으므로(CONVENTIONS.md 6절), 같은 내보내기 코드(twintilt/rl/export.py)로 작은 MAPPO 모양 정책을
만들어 넣는다. ENV_VERSION을 올리면 다시 실행한다. 저장소 루트에서:

    python tests/data/make_policy_data.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from twintilt.envs import ENV_VERSION
from twintilt.envs.env_single import OBS_DIM
from twintilt.rl.export import (
    META_PREFIX,
    ExportedPolicy,
    export_onnx,
    make_metadata,
    torch_actions,
)
from twintilt.rl.mappo.policy import JointActor, MultiAgentPolicy

OUT = Path(__file__).resolve().parent / "policy"
SEED = 0
RANDOM_OBS = 30


def make_policy() -> ExportedPolicy:
    torch.manual_seed(SEED)
    policy = MultiAgentPolicy(share_actor=False, hidden_sizes=(16, 16))
    # 초기 출력층은 행동이 거의 0이라 비교가 약하다. 일부 행동이 [-1, 1] 밖으로 나가 잘리게 한다
    for actor in policy.actors:
        torch.nn.init.normal_(actor.mean_net[-1].weight, std=1.0)
    meta = {
        "env_version": ENV_VERSION,
        "randomize": None,
        "seed": SEED,
        "global_step": 0,
    }
    metadata = make_metadata("mappo", Path("tests/data/make_policy_data.py"), meta)
    metadata[f"{META_PREFIX}exported_at"] = "fixture"  # 다시 만들어도 같은 값
    return ExportedPolicy(JointActor(policy).eval(), metadata)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    policy = make_policy()
    export_onnx(policy, OUT / "policy.onnx")
    # 다른 ENV_VERSION으로 학습한 정책 (C++이 거부해야 한다)
    export_onnx(
        policy,
        OUT / "policy_old_env.onnx",
        {f"{META_PREFIX}env_version": str(ENV_VERSION - 1)},
    )

    rng = np.random.default_rng(SEED)
    obs = np.concatenate(
        [
            np.zeros((1, OBS_DIM)),
            np.ones((1, OBS_DIM)),
            -np.ones((1, OBS_DIM)),
            rng.uniform(-1.5, 1.5, (RANDOM_OBS, OBS_DIM)),
        ]
    ).astype(np.float32)
    actions = torch_actions(policy, obs)
    lines = [
        "# make_policy_data.py가 만든 파일. 한 줄에 관측 11개, PyTorch 행동 4개",
        f"# env_version {ENV_VERSION}",
    ]
    for o, a in zip(obs, actions):
        lines.append(" ".join(f"{v:.9g}" for v in [*o, *a]))
    (OUT / "expected.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
