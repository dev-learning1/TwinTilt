"""정책 ONNX 내보내기(twintilt.rl.export, scripts/export_onnx.py) 시험.

CONVENTIONS.md 1.4절: 같은 입력에서 ONNX 정책 출력과 PyTorch 정책 출력이 같아야 한다.
"""

from __future__ import annotations

import dataclasses
import json
import shutil

import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from twintilt.envs import ENV_VERSION
from twintilt.envs.env_multi import AGENTS
from twintilt.envs.env_single import ACTION_DIM, OBS_DIM, MazeTiltSingleEnv
from twintilt.envs.randomize import load_randomize_config
from twintilt.rl.evaluation import evaluate_run
from twintilt.rl.export import (
    META_PREFIX,
    OnnxPredictor,
    check_parity,
    export_onnx,
    load_policy,
    onnx_actions,
    read_metadata,
)
from twintilt.rl.history import Run, load_run
from twintilt.rl.mappo.policy import MultiAgentPolicy
from twintilt.sim.maze_gen import curriculum_maze

# 학습 때 켠 랜덤화 설정 (run_config·체크포인트 메타데이터 형식)
RANDOMIZE = load_randomize_config().to_dict()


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


# ── 내보낸 ONNX를 실행 설정으로 평가 (evaluate_run(onnx=...)) ─────────────


def make_run(root, algo: str, randomize) -> Run:
    """짧은 에피소드(30스텝) 실행 폴더."""
    from twintilt.envs.obs import load_env_config
    from twintilt.envs.reward import RewardConfig
    from twintilt.sim.maze_model import REPO_ROOT

    env = load_env_config(REPO_ROOT / "configs" / "env.yaml")
    env["episode"] = {**env["episode"], "max_steps": 30}
    config = {
        "algo": algo,
        "exp_id": "x",
        "seed": 0,
        "env_version": ENV_VERSION,
        "env": env,
        "reward": dataclasses.asdict(RewardConfig()),
        "randomize": randomize,
    }
    path = root / algo / f"env-v{ENV_VERSION}" / "x_s0"
    (path / "checkpoints").mkdir(parents=True)
    (path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return load_run(path)


def assert_same_episodes(a, b, reward: bool = True):
    """정책 행동으로 정해지는 지표가 같다. MAPPO 기록의 보상은 첫 팔의 보상이라 단일 환경과 다르다.

    ONNX와 PyTorch 행동은 float 반올림만큼(1e-7) 다르고, 공이 벽에 부딪히며 이 차이가 커진다
    (30스텝에서 1e-4 수준). 끝난 방식·스텝 수는 같아야 하고 연속값은 1%까지 허용한다.
    """
    for stage in a:
        for x, y in zip(a[stage].records, b[stage].records, strict=True):
            assert (x.maze, x.end, x.steps, x.time_sec) == (
                y.maze,
                y.end,
                y.steps,
                y.time_sec,
            )
            assert x.tilt_change_mean_deg == pytest.approx(
                y.tilt_change_mean_deg, rel=1e-2
            )
            assert x.entry_speeds_mps == pytest.approx(y.entry_speeds_mps, rel=1e-2)
            if reward:
                assert x.reward == pytest.approx(y.reward, rel=1e-2)


def test_evaluate_ppo_onnx_same_as_checkpoint(ppo_checkpoint, tmp_path):
    path, _ = ppo_checkpoint
    run = make_run(tmp_path, "ppo", RANDOMIZE)
    for suffix in (".zip", ".json"):
        shutil.copy(
            path.with_suffix(suffix), run.path / "checkpoints" / f"best{suffix}"
        )
    onnx = export_onnx(
        load_policy(run.path / "checkpoints" / "best.zip"), tmp_path / "p.onnx"
    )
    kwargs = {"stages": (1, 3), "episodes": 3, "seed": 7}
    assert_same_episodes(
        evaluate_run(run, **kwargs), evaluate_run(run, **kwargs, onnx=onnx)
    )


def test_evaluate_mappo_onnx_same_as_checkpoint(tmp_path):
    """MAPPO 체크포인트는 멀티 환경, ONNX는 단일 환경으로 평가하지만 결과가 같다."""
    run = make_run(tmp_path, "mappo", None)
    save_mappo(run.path / "checkpoints" / "best.pt", share_actor=False)
    onnx = export_onnx(
        load_policy(run.path / "checkpoints" / "best.pt"), tmp_path / "m.onnx"
    )
    kwargs = {"stages": (2, 4), "episodes": 3, "seed": 7}
    assert_same_episodes(
        evaluate_run(run, **kwargs),
        evaluate_run(run, **kwargs, onnx=onnx),
        reward=False,
    )


def test_evaluate_onnx_refuses_other_run(ppo_checkpoint, tmp_path):
    path, _ = ppo_checkpoint
    onnx = export_onnx(load_policy(path), tmp_path / "p.onnx")  # ppo, 랜덤화 켬
    with pytest.raises(ValueError, match="랜덤화"):
        evaluate_run(
            make_run(tmp_path / "a", "ppo", None), stages=(1,), episodes=1, onnx=onnx
        )
    with pytest.raises(ValueError, match="알고리즘"):
        evaluate_run(
            make_run(tmp_path / "b", "mappo", RANDOMIZE), stages=(1,), onnx=onnx
        )
    with pytest.raises(FileNotFoundError):
        evaluate_run(
            make_run(tmp_path / "c", "ppo", RANDOMIZE), onnx=tmp_path / "없음.onnx"
        )


def test_onnx_predictor_single_and_batch(ppo_checkpoint, tmp_path):
    path, model = ppo_checkpoint
    predictor = OnnxPredictor(export_onnx(load_policy(path), tmp_path / "p.onnx"))
    obs = random_obs(5)
    expected, _ = model.predict(obs, deterministic=True)
    np.testing.assert_allclose(predictor.predict(obs)[0], expected, atol=1e-5)
    np.testing.assert_allclose(predictor.predict(obs[0])[0], expected[0], atol=1e-5)
    assert predictor.metadata[f"{META_PREFIX}algo"] == "ppo"
