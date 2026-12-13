"""학습한 정책을 불러와 학습 환경에서 에피소드를 이어서 실행한다 (보여 주기용)."""

from __future__ import annotations

from pathlib import Path

import yaml

from twintilt.envs.env_multi import AGENTS, MazeTiltMultiEnv
from twintilt.rl.mappo.policy import MultiAgentPolicy
from twintilt.rl.mappo.trainer import BEST_CHECKPOINT, load_checkpoint
from twintilt.sim.maze_gen import curriculum_maze

PAUSE_AFTER_EPISODE_SEC = 1.0


def _run_config(checkpoint: Path) -> dict:
    """체크포인트가 있는 실행 폴더의 config.yaml."""
    return yaml.safe_load((checkpoint.parents[1] / "config.yaml").read_text("utf-8"))


def find_checkpoint(runs: Path) -> Path:
    """runs/mappo에서 커리큘럼 단계가 가장 높고, 그중 가장 새로운 best.pt.

    Raises:
        FileNotFoundError: 학습한 정책이 없을 때.
    """
    found = list((runs / "mappo").rglob(f"checkpoints/{BEST_CHECKPOINT}"))
    if not found:
        raise FileNotFoundError(f"{runs}/mappo에 학습한 정책(best.pt)이 없습니다")
    return max(found, key=lambda p: (_run_config(p).get("stage", 0), p.stat().st_mtime))


class PolicyEpisodes:
    """정책이 환경을 한 제어 스텝씩 진행한다. 에피소드가 끝나면 잠시 뒤 다시 시작한다."""

    def __init__(self, checkpoint: Path) -> None:
        config = _run_config(checkpoint)
        mappo = config["mappo"]
        self.run = checkpoint.parents[1].name
        self.stage = config.get("stage", 1)
        self.maze = curriculum_maze(self.stage)
        self.env = MazeTiltMultiEnv(self.maze)
        self.policy = MultiAgentPolicy(
            mappo["share_actor"], mappo["hidden_sizes"], mappo["log_std_init"]
        )
        self.policy.load_state_dict(load_checkpoint(checkpoint)["policy"])
        self.period = self.env.core.control_period_sec
        self.episodes = self.successes = 0
        self._obs, _ = self.env.reset(seed=0)
        self._pause = 0

    def step(self) -> None:
        if not self.env.agents:
            self._pause -= 1
            if self._pause <= 0:
                self._obs, _ = self.env.reset()
            return
        actions, _ = self.policy.act(self._obs, deterministic=True)
        self._obs, _, terminations, truncations, infos = self.env.step(actions)
        agent = AGENTS[0]
        if terminations[agent] or truncations[agent]:
            self.episodes += 1
            self.successes += bool(infos[agent]["is_success"])
            self._pause = round(PAUSE_AFTER_EPISODE_SEC / self.period)
