"""학습한 정책을 ONNX로 내보낸다 (계획서 기능 18의 앞부분, CONVENTIONS.md 1.4·7.4절).

실제 로봇의 C++ 실행 파일(run_real)은 ONNX 파일만 읽는다. PPO와 MAPPO 모두 같은 형태로 내보내므로
run_real은 알고리즘을 몰라도 된다:

- 입력 ``obs``: (batch, 11) float32, docs/obs_spec.md 3절 관측
- 출력 ``action``: (batch, 4) float32 ∈ [-1, 1], 순서 (arm_l 높이, arm_l 손목, arm_r 높이, arm_r 손목)
  (obs_spec 4절). 결정적 행동(분포의 평균)을 [-1, 1]로 자른 값이고, 자동 평가와 같은 행동이다

메타데이터(ONNX ``metadata_props``, 값은 모두 문자열)에 ENV_VERSION과 랜덤화 설정을 체크포인트에서 그대로
옮긴다. run_real은 ``twintilt.env_version``이 현재 코드와 다르면 실행을 거부한다 (CONVENTIONS.md 7.4절).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from twintilt.envs import ENV_VERSION
from twintilt.envs.env_multi import AGENTS
from twintilt.envs.env_single import ACTION_DIM, OBS_DIM

INPUT_NAME = "obs"
OUTPUT_NAME = "action"
META_PREFIX = "twintilt."
# 내보낸 정책과 원래 정책의 출력 차이 허용치 (float32 MLP, 행동 [-1, 1])
PARITY_ATOL = 1e-5


@dataclass(frozen=True)
class ExportedPolicy:
    """내보낼 결정적 정책과 메타데이터."""

    actor: nn.Module  # obs (B, 11) → action (B, 4) ∈ [-1, 1]
    metadata: dict[str, str]


class PpoActor(nn.Module):
    """SB3 PPO의 결정적 행동: 평균 행동을 행동 공간 [-1, 1]로 자른다 (``model.predict(deterministic=True)``와 같다)."""

    def __init__(self, sb3_policy) -> None:
        super().__init__()
        self.features = sb3_policy.pi_features_extractor
        self.mlp = sb3_policy.mlp_extractor
        self.action_net = sb3_policy.action_net

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        latent = self.mlp.forward_actor(self.features(obs))
        return self.action_net(latent).clamp(-1.0, 1.0)


def make_metadata(algo: str, checkpoint: Path, meta: dict[str, Any]) -> dict[str, str]:
    """체크포인트 메타데이터(env_version, randomize, seed, global_step) → ONNX 메타데이터."""
    if meta["env_version"] != ENV_VERSION:
        raise ValueError(
            f"ENV_VERSION이 다릅니다: 체크포인트 {meta['env_version']}, 지금 {ENV_VERSION}"
        )
    return {
        f"{META_PREFIX}env_version": str(meta["env_version"]),
        # 끈 실행은 "null" (CONVENTIONS.md 7.4절: 없거나 null)
        f"{META_PREFIX}randomize": json.dumps(meta.get("randomize"), sort_keys=True),
        f"{META_PREFIX}algo": algo,
        f"{META_PREFIX}seed": str(meta.get("seed")),
        f"{META_PREFIX}global_step": str(meta.get("global_step")),
        f"{META_PREFIX}checkpoint": str(checkpoint),
        f"{META_PREFIX}obs_dim": str(OBS_DIM),
        f"{META_PREFIX}action_dim": str(ACTION_DIM),
        f"{META_PREFIX}action_order": "arm_l_height,arm_l_wrist,arm_r_height,arm_r_wrist",
        f"{META_PREFIX}exported_at": datetime.now().isoformat(timespec="seconds"),
    }


def load_ppo(checkpoint: str | Path) -> ExportedPolicy:
    """SB3 PPO 체크포인트(<이름>.zip, 옆에 <이름>.json 메타데이터)."""
    from stable_baselines3 import PPO

    from twintilt.rl.ppo.trainer import load_checkpoint_meta

    checkpoint = Path(checkpoint)
    metadata = make_metadata("ppo", checkpoint, load_checkpoint_meta(checkpoint))
    model = PPO.load(checkpoint, device="cpu")
    return ExportedPolicy(PpoActor(model.policy).eval(), metadata)


def load_mappo(checkpoint: str | Path) -> ExportedPolicy:
    """MAPPO 체크포인트(<이름>.pt). 두 팔의 행동을 (arm_l, arm_r) 순서로 이어 4차원으로 낸다."""
    from twintilt.rl.mappo.policy import JointActor, MultiAgentPolicy
    from twintilt.rl.mappo.trainer import load_checkpoint

    checkpoint = Path(checkpoint)
    data = load_checkpoint(checkpoint)
    metadata = make_metadata("mappo", checkpoint, data)
    config = data["config"]
    policy = MultiAgentPolicy(
        config["share_actor"], config["hidden_sizes"], config["log_std_init"]
    )
    policy.load_state_dict(data["policy"])
    assert len(AGENTS) * 2 == ACTION_DIM
    return ExportedPolicy(JointActor(policy).eval(), metadata)


def load_policy(checkpoint: str | Path) -> ExportedPolicy:
    """확장자로 알고리즘을 고른다: .zip은 PPO, .pt는 MAPPO."""
    suffix = Path(checkpoint).suffix
    if suffix == ".zip":
        return load_ppo(checkpoint)
    if suffix == ".pt":
        return load_mappo(checkpoint)
    raise ValueError(f"모르는 체크포인트 형식입니다 (.zip 또는 .pt): {checkpoint}")


def export_onnx(
    policy: ExportedPolicy,
    out: str | Path,
    extra_metadata: dict[str, str] | None = None,
) -> Path:
    """ONNX 파일 하나(가중치 포함)로 저장한다. batch 차원은 가변이다."""
    import onnx

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    example = torch.zeros((1, OBS_DIM), dtype=torch.float32)
    with torch.no_grad():
        program = torch.onnx.export(
            policy.actor,
            (example,),
            input_names=[INPUT_NAME],
            output_names=[OUTPUT_NAME],
            dynamic_shapes=({0: torch.export.Dim("batch", min=1)},),
            dynamo=True,
            external_data=False,
            verbose=False,
        )
    model = program.model_proto
    metadata = {**policy.metadata, **(extra_metadata or {})}
    del model.metadata_props[:]
    for key, value in sorted(metadata.items()):
        model.metadata_props.add(key=key, value=value)
    onnx.checker.check_model(model)
    onnx.save(model, out)
    return out


def read_metadata(path: str | Path) -> dict[str, str]:
    """ONNX 파일의 메타데이터."""
    import onnx

    model = onnx.load(path, load_external_data=False)
    return {p.key: p.value for p in model.metadata_props}


class OnnxPredictor:
    """ONNX 정책을 SB3 모델처럼 ``predict(obs, deterministic=True)``로 쓴다 (자동 평가용).

    PPO·MAPPO 어느 쪽에서 내보냈든 관측 11 → 행동 4라 단일 환경으로 평가한다. 행동은 항상
    결정적이다 (deterministic은 Predictor 형식을 맞추려고 받기만 한다).
    """

    def __init__(self, path: str | Path) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = (
            1  # 평가는 프로세스마다 한 코어 (scripts/evaluate.py)
        )
        options.inter_op_num_threads = 1
        self.path = Path(path)
        self.session = ort.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        self.metadata: dict[str, str] = dict(
            self.session.get_modelmeta().custom_metadata_map
        )

    def predict(
        self, observation: np.ndarray, deterministic: bool = True
    ) -> tuple[np.ndarray, None]:
        obs = np.asarray(observation, dtype=np.float32)
        batch = obs.reshape(1, -1) if obs.ndim == 1 else obs
        action = self.session.run([OUTPUT_NAME], {INPUT_NAME: batch})[0]
        return (action[0] if obs.ndim == 1 else action), None


def check_onnx_for_run(metadata: dict[str, str], run) -> None:
    """ONNX 정책이 그 실행에서 나온 것과 같은 조건인지 확인한다 (평가 환경은 실행 설정을 쓴다).

    Raises:
        ValueError: ENV_VERSION, 알고리즘, 학습 랜덤화 설정 중 하나라도 다를 때.
    """
    version = metadata.get(f"{META_PREFIX}env_version")
    if version != str(ENV_VERSION):
        raise ValueError(
            f"ONNX의 ENV_VERSION이 다릅니다: ONNX {version}, 지금 {ENV_VERSION}"
        )
    algo = metadata.get(f"{META_PREFIX}algo")
    if algo != run.algo:
        raise ValueError(
            f"ONNX 알고리즘({algo})이 실행({run.run_id}, {run.algo})과 다릅니다"
        )
    randomize = json.loads(metadata.get(f"{META_PREFIX}randomize", "null"))
    if randomize != run.randomize:
        raise ValueError(f"ONNX의 랜덤화 설정이 실행({run.run_id})과 다릅니다")


def onnx_actions(path: str | Path, obs: np.ndarray) -> np.ndarray:
    """ONNX Runtime으로 행동 (B, 4)를 구한다."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session.run([OUTPUT_NAME], {INPUT_NAME: np.asarray(obs, dtype=np.float32)})[
        0
    ]


def torch_actions(policy: ExportedPolicy, obs: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return policy.actor(torch.as_tensor(obs, dtype=torch.float32)).numpy()


def check_parity(
    policy: ExportedPolicy, path: str | Path, obs: np.ndarray, atol: float = PARITY_ATOL
) -> float:
    """같은 관측에서 ONNX Runtime과 PyTorch 행동의 최대 차이. atol을 넘으면 ValueError."""
    diff = float(np.abs(onnx_actions(path, obs) - torch_actions(policy, obs)).max())
    if not diff <= atol:
        raise ValueError(
            f"ONNX와 PyTorch 행동이 다릅니다: 최대 차이 {diff:.3g} > {atol:g}"
        )
    return diff
