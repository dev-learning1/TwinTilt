"""학습한 정책(PPO, MAPPO)을 불러와 학습 환경에서 에피소드를 이어서 실행한다 (보여 주기용)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from twintilt.envs import ENV_VERSION
from twintilt.envs.env_multi import AGENTS, MazeTiltMultiEnv
from twintilt.envs.env_single import MazeTiltSingleEnv
from twintilt.rl.evaluation import load_mappo_policy
from twintilt.rl.history import load_run
from twintilt.sim.maze_gen import curriculum_maze
from twintilt.sim.maze_model import REPO_ROOT

PLAY_YAML = REPO_ROOT / "configs" / "sim_play.yaml"

PAUSE_AFTER_EPISODE_SEC = 1.0
# 커리큘럼 정책은 목표가 4단계(무작위 미로)로 기록된다. 화면에는 실물과 같은 미로(3단계)를 보여 준다
MAX_STAGE = 3


def load_play_config(path: Path = PLAY_YAML) -> tuple[dict[str, Path], float]:
    """시작 버튼이 실행할 정책(알고리즘 → 파일)과 행동 크기."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    policies = {algo: REPO_ROOT / file for algo, file in raw["policies"].items()}
    return policies, float(raw["action_scale"])


class PolicyEpisodes:
    """정책이 환경을 한 제어 스텝씩 진행한다. 에피소드가 끝나면 잠시 뒤 다시 시작한다.

    도메인 랜덤화는 끈다. 화면의 성공 수는 보여 주기용이며 평가 지표가 아니다.
    """

    def __init__(self, checkpoint: Path, action_scale: float = 1.0) -> None:
        """
        Args:
            checkpoint: <실행>/checkpoints/ 안의 정책 파일.
            action_scale: 정책 행동에 곱하는 크기 (0, 1]. run_real의 --action-scale과 같다.

        Raises:
            FileNotFoundError: 정책 파일이나 그 실행의 config.yaml이 없을 때.
            ValueError: ENV_VERSION이 지금 코드와 다르거나, 모르는 알고리즘이거나, 행동 크기가 범위 밖일 때.
        """
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"정책 파일이 없습니다: {checkpoint}")
        if not 0.0 < action_scale <= 1.0:
            raise ValueError(f"행동 크기는 (0, 1]이어야 합니다: {action_scale}")
        self.action_scale = action_scale
        run = load_run(checkpoint.parents[1])
        if run.env_version != ENV_VERSION:
            raise ValueError(
                f"{run.run_id}: ENV_VERSION이 다릅니다 (정책 {run.env_version}, 지금 {ENV_VERSION})"
            )
        self.run = run.path.name
        self.algo = run.algo
        self.stage = min(run.stage or 1, MAX_STAGE)
        self.maze = curriculum_maze(self.stage)
        env_config = run.config.get("env")
        if run.algo == "ppo":
            from stable_baselines3 import PPO

            self.env = MazeTiltSingleEnv(self.maze, env_config)
            self._policy = PPO.load(checkpoint, device="cpu")
            self._step_env = self._step_single
        elif run.algo == "mappo":
            self.env = MazeTiltMultiEnv(self.maze, env_config)
            self._policy = load_mappo_policy(checkpoint)
            self._step_env = self._step_multi
        else:
            raise ValueError(f"모르는 알고리즘입니다: {run.algo}")
        self.period = self.env.core.control_period_sec
        self.restart()

    def restart(self) -> None:
        """성공 수를 지우고 처음부터 다시 한다. 공의 출발 위치는 매번 같은 순서로 나온다."""
        self.episodes = self.successes = 0
        self.last_episode_sec: float | None = None
        self._obs, _ = self.env.reset(seed=0)
        self._pause = 0  # 0보다 크면 에피소드가 끝나 쉬는 중

    def step(self) -> None:
        if self._pause > 0:
            self._pause -= 1
            if self._pause == 0:
                self._obs, _ = self.env.reset()
            return
        done, success = self._step_env()
        if done:
            self.episodes += 1
            self.successes += success
            self.last_episode_sec = self.env.core.step_count * self.period
            self._pause = max(1, round(PAUSE_AFTER_EPISODE_SEC / self.period))

    def _scaled(self, action: np.ndarray) -> np.ndarray:
        """환경과 run_real은 행동을 [-1, 1]로 자른다. 자른 뒤에 크기를 곱해야 run_real과 같다."""
        return np.clip(action, -1.0, 1.0) * self.action_scale

    def _step_single(self) -> tuple[bool, bool]:
        action, _ = self._policy.predict(self._obs, deterministic=True)
        self._obs, _, terminated, truncated, info = self.env.step(self._scaled(action))
        return terminated or truncated, bool(info["is_success"])

    def _step_multi(self) -> tuple[bool, bool]:
        actions, _ = self._policy.act(self._obs, deterministic=True)
        self._obs, _, terminations, truncations, infos = self.env.step(
            {agent: self._scaled(action) for agent, action in actions.items()}
        )
        agent = AGENTS[0]
        return (
            terminations[agent] or truncations[agent],
            bool(infos[agent]["is_success"]),
        )
