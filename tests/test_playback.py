"""보여 줄 정책 고르기와 재생 (twintilt/rl/playback.py)."""

from __future__ import annotations

import os

import pytest
import torch
import yaml

from twintilt.envs import ENV_VERSION
from twintilt.envs.env_single import MazeTiltSingleEnv
from twintilt.rl.mappo.config import MappoConfig
from twintilt.rl.mappo.policy import MultiAgentPolicy
from twintilt.rl.playback import PolicyEpisodes, find_checkpoint

BEST = {"ppo": "best.zip", "mappo": "best.pt"}


def _run(runs, algo, name, stage, version=ENV_VERSION, mtime=0):
    path = runs / algo / f"env-v{version}" / f"{name}_s0"
    (path / "checkpoints").mkdir(parents=True)
    config = {"algo": algo, "seed": 0, "stage": stage, "env_version": version}
    (path / "config.yaml").write_text(yaml.safe_dump(config))
    best = path / "checkpoints" / BEST[algo]
    best.write_bytes(b"")
    os.utime(best, (mtime, mtime))
    return best


def test_prefers_highest_stage_then_newest_of_both_algorithms(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_checkpoint(tmp_path)
    _run(tmp_path, "ppo", "old-env", 4, version=ENV_VERSION - 1, mtime=90)
    with pytest.raises(FileNotFoundError):
        find_checkpoint(tmp_path)  # 다른 ENV_VERSION은 고르지 않는다
    stage3 = _run(tmp_path, "mappo", "stage3", 3, mtime=10)
    _run(tmp_path, "ppo", "stage1", 1, mtime=50)
    assert find_checkpoint(tmp_path) == stage3
    _run(tmp_path, "mappo", "curriculum", 4, mtime=20)
    newest = _run(tmp_path, "ppo", "curriculum", 4, mtime=30)
    assert find_checkpoint(tmp_path) == newest


def _write_policy(path, algo):
    if algo == "ppo":
        from stable_baselines3 import PPO

        PPO("MlpPolicy", MazeTiltSingleEnv(), n_steps=8, batch_size=8).save(path)
        return
    config = MappoConfig().to_dict()
    policy = MultiAgentPolicy(
        config["share_actor"], config["hidden_sizes"], config["log_std_init"]
    )
    data = {
        "env_version": ENV_VERSION,
        "config": config,
        "policy": policy.state_dict(),
    }
    torch.save(data, path)


@pytest.mark.parametrize("algo", ["ppo", "mappo"])
def test_plays_curriculum_policy_on_the_real_maze(tmp_path, algo):
    """목표가 4단계인 정책도 실제 미로(3단계)에서 재생하고, 끝나면 쉬었다가 다시 시작한다."""
    best = _run(tmp_path, algo, "curriculum", 4)
    _write_policy(best, algo)
    episodes = PolicyEpisodes(best)
    assert episodes.stage == 3
    assert episodes.run == "curriculum_s0"
    step_env = episodes._step_env
    episodes._step_env = lambda: (step_env(), (True, True))[1]  # 한 스텝에 성공
    episodes.step()
    assert (episodes.episodes, episodes.successes) == (1, 1)
    pause = round(1.0 / episodes.period)
    for _ in range(pause - 1):
        episodes.step()
    assert episodes.env.core.step_count == 1  # 아직 쉬는 중
    episodes.step()
    assert episodes.env.core.step_count == 0  # 다시 시작
    episodes._step_env = step_env
    episodes.step()
    assert episodes.env.core.step_count == 1
    assert episodes.episodes == 1


def test_rejects_policy_of_another_env_version(tmp_path):
    with pytest.raises(ValueError, match="ENV_VERSION"):
        PolicyEpisodes(_run(tmp_path, "ppo", "old", 3, version=ENV_VERSION - 1))
