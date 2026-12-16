"""정책 ONNX 내보내기(twintilt.rl.export, scripts/export_onnx.py) 시험.

CONVENTIONS.md 1.4절: 같은 입력에서 ONNX 정책 출력과 PyTorch 정책 출력이 같아야 한다.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from twintilt.envs import ENV_VERSION
from twintilt.envs.env_multi import AGENTS
from twintilt.envs.env_single import ACTION_DIM, OBS_DIM, MazeTiltSingleEnv
from twintilt.rl.export import (
    META_PREFIX,
    check_parity,
    export_onnx,
    load_policy,
    onnx_actions,
    read_metadata,
)
from twintilt.rl.mappo.policy import MultiAgentPolicy
from twintilt.sim.maze_gen import curriculum_maze

RANDOMIZE = {"step": {"camera_noise_m": 0.002}, "episode": {"obs_delay_steps": [0, 1]}}


def random_obs(n: int = 500, seed: int = 0) -> np.ndarray:
    return (
        np.random.default_rng(seed).uniform(-1.5, 1.5, (n, OBS_DIM)).astype(np.float32)
    )


def _spread(linear: torch.nn.Linear) -> None:
    """초기 출력층은 행동이 거의 0이라 비교가 약하다. 행동이 [-1, 1] 밖까지 퍼지게 한다."""
    torch.nn.init.normal_(linear.weight, std=1.0)


@pytest.fixture(scope="module")
def ppo_checkpoint(tmp_path_factory):
    from stable_baselines3 import PPO

    torch.manual_seed(0)
    model = PPO(
        "MlpPolicy",
        MazeTiltSingleEnv(),
        policy_kwargs={
            "net_arch": {"pi": [16, 16], "vf": [16, 16]},
            "activation_fn": torch.nn.Tanh,
        },
        seed=0,
        device="cpu",
    )
    _spread(model.policy.action_net)
    path = tmp_path_factory.mktemp("ppo") / "best.zip"
    model.save(path)
    meta = {
        "env_version": ENV_VERSION,
        "randomize": RANDOMIZE,
        "seed": 3,
        "global_step": 123,
    }
    path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    return path, model


def save_mappo(
    path, share_actor: bool, env_version: int = ENV_VERSION
) -> MultiAgentPolicy:
    torch.manual_seed(1)
    policy = MultiAgentPolicy(share_actor, hidden_sizes=(16, 16))
    for actor in policy.actors:
        _spread(actor.mean_net[-1])
    torch.save(
        {
            "policy": policy.state_dict(),
            "config": {
                "share_actor": share_actor,
                "hidden_sizes": [16, 16],
                "log_std_init": 0.0,
            },
            "env_version": env_version,
            "randomize": None,
            "seed": 1,
            "global_step": 0,
        },
        path,
    )
    return policy


def test_ppo_onnx_matches_sb3_predict(ppo_checkpoint, tmp_path):
    path, model = ppo_checkpoint
    out = export_onnx(load_policy(path), tmp_path / "ppo.onnx")
    obs = random_obs()
    expected, _ = model.predict(obs, deterministic=True)
    got = onnx_actions(out, obs)
    assert got.shape == (len(obs), ACTION_DIM)
    np.testing.assert_allclose(got, expected, atol=1e-5)
    assert got.min() == -1.0 and got.max() == 1.0  # [-1, 1]로 자른다
    # batch 1도 된다 (run_real은 한 번에 관측 하나)
    np.testing.assert_allclose(onnx_actions(out, obs[:1]), expected[:1], atol=1e-5)


def test_ppo_onnx_matches_along_episode(ppo_checkpoint, tmp_path):
    """환경에서 SB3로 한 판 돌린 관측들에서도 ONNX 행동이 같다."""
    path, model = ppo_checkpoint
    out = export_onnx(load_policy(path), tmp_path / "ppo.onnx")
    env = MazeTiltSingleEnv(curriculum_maze(3))
    obs, _ = env.reset(seed=0)
    seen, actions = [], []
    for _ in range(200):
        action, _ = model.predict(obs, deterministic=True)
        seen.append(obs)
        actions.append(action)
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    env.close()
    np.testing.assert_allclose(
        onnx_actions(out, np.array(seen)), np.array(actions), atol=1e-5
    )


@pytest.mark.parametrize("share_actor", [False, True])
def test_mappo_onnx_matches_policy_act(tmp_path, share_actor):
    policy = save_mappo(tmp_path / "best.pt", share_actor)
    out = export_onnx(load_policy(tmp_path / "best.pt"), tmp_path / "mappo.onnx")
    obs = random_obs(50)
    got = onnx_actions(out, obs)
    for row, o in zip(got, obs):
        actions, _ = policy.act({a: o for a in AGENTS}, deterministic=True)
        expected = np.clip(np.concatenate([actions[a] for a in AGENTS]), -1, 1)
        np.testing.assert_allclose(row, expected, atol=1e-5)
    assert read_metadata(out)[f"{META_PREFIX}algo"] == "mappo"


def test_metadata_carries_env_version_and_randomize(ppo_checkpoint, tmp_path):
    path, _ = ppo_checkpoint
    out = export_onnx(
        load_policy(path), tmp_path / "ppo.onnx", {f"{META_PREFIX}exp_id": "x"}
    )
    meta = read_metadata(out)
    assert meta[f"{META_PREFIX}env_version"] == str(ENV_VERSION)
    assert json.loads(meta[f"{META_PREFIX}randomize"]) == RANDOMIZE
    assert meta[f"{META_PREFIX}algo"] == "ppo"
    assert meta[f"{META_PREFIX}seed"] == "3"
    assert meta[f"{META_PREFIX}obs_dim"] == str(OBS_DIM)
    assert meta[f"{META_PREFIX}action_dim"] == str(ACTION_DIM)
    assert meta[f"{META_PREFIX}exp_id"] == "x"


def test_randomize_off_is_null(tmp_path):
    save_mappo(tmp_path / "best.pt", share_actor=False)
    out = export_onnx(load_policy(tmp_path / "best.pt"), tmp_path / "m.onnx")
    assert read_metadata(out)[f"{META_PREFIX}randomize"] == "null"


def test_rejects_other_env_version_and_unknown_format(tmp_path):
    save_mappo(tmp_path / "old.pt", share_actor=False, env_version=ENV_VERSION - 1)
    with pytest.raises(ValueError, match="ENV_VERSION"):
        load_policy(tmp_path / "old.pt")
    with pytest.raises(ValueError, match="형식"):
        load_policy(tmp_path / "policy.pkl")


def test_check_parity_detects_mismatch(ppo_checkpoint, tmp_path):
    path, _ = ppo_checkpoint
    policy = load_policy(path)
    out = export_onnx(policy, tmp_path / "ppo.onnx")
    assert check_parity(policy, out, random_obs()) < 1e-5
    with torch.no_grad():
        policy.actor.action_net.bias += 0.1  # 내보낸 뒤 원래 정책이 바뀜
    with pytest.raises(ValueError, match="다릅니다"):
        check_parity(policy, out, random_obs())


def test_cpp_env_version_matches_python():
    """C++ kEnvVersion(run_real이 ONNX를 거부하는 기준)이 Python ENV_VERSION과 같다."""
    import twintilt_core

    assert twintilt_core.ENV_VERSION == ENV_VERSION


def test_cpp_policy_fixture_is_current():
    """C++ 시험용 정책(tests/data/policy)이 지금 ENV_VERSION이고 정답 행동과 맞는다.

    ENV_VERSION을 올리면 tests/data/make_policy_data.py를 다시 실행한다.
    """
    from twintilt.sim.maze_model import REPO_ROOT

    data = REPO_ROOT / "tests" / "data" / "policy"
    assert read_metadata(data / "policy.onnx")[f"{META_PREFIX}env_version"] == str(
        ENV_VERSION
    )
    assert read_metadata(data / "policy_old_env.onnx")[
        f"{META_PREFIX}env_version"
    ] != str(ENV_VERSION)
    rows = np.loadtxt(data / "expected.txt", dtype=np.float32)
    np.testing.assert_allclose(
        onnx_actions(data / "policy.onnx", rows[:, :OBS_DIM]),
        rows[:, OBS_DIM:],
        atol=1e-5,
    )
