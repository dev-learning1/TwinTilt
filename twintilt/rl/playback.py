"""학습한 정책(PPO, MAPPO)을 불러와 학습 환경에서 에피소드를 이어서 실행한다 (보여 주기용)."""

from __future__ import annotations

from pathlib import Path

from twintilt.envs import ENV_VERSION
from twintilt.envs.env_multi import AGENTS, MazeTiltMultiEnv
from twintilt.envs.env_single import MazeTiltSingleEnv
from twintilt.rl.evaluation import load_mappo_policy
from twintilt.rl.history import load_run
from twintilt.sim.maze_gen import curriculum_maze

PAUSE_AFTER_EPISODE_SEC = 1.0
# 커리큘럼 정책은 목표가 4단계(무작위 미로)로 기록된다. 화면에는 실물과 같은 미로(3단계)를 보여 준다
MAX_STAGE = 3


def find_checkpoint(runs: Path) -> Path:
    """지금 ENV_VERSION의 실행에서 커리큘럼 단계가 가장 높고, 그중 best를 가장 최근에 저장한 정책.

    학습 중인 실행도 고른다. 특정 정책을 보려면 이 함수 대신 파일을 직접 준다.

    Raises:
        FileNotFoundError: 학습한 정책이 없을 때.
    """
    found = [
        path
        for pattern in ("ppo/*/*/checkpoints/best.zip", "mappo/*/*/checkpoints/best.pt")
        for path in runs.glob(pattern)
    ]
    stages = {}
    for path in found:
        run = load_run(path.parents[1])
        if run.env_version == ENV_VERSION:
            stages[path] = run.stage or 0
    if not stages:
        raise FileNotFoundError(
            f"{runs}에 ENV_VERSION {ENV_VERSION}로 학습한 정책이 없습니다 "
            "(ppo의 best.zip 또는 mappo의 best.pt)"
        )
    return max(stages, key=lambda path: (stages[path], path.stat().st_mtime))


class PolicyEpisodes:
    """정책이 환경을 한 제어 스텝씩 진행한다. 에피소드가 끝나면 잠시 뒤 다시 시작한다.

    도메인 랜덤화는 끈다. 화면의 성공 수는 보여 주기용이며 평가 지표가 아니다.
    """

    def __init__(self, checkpoint: Path) -> None:
        """
        Raises:
            ValueError: ENV_VERSION이 지금 코드와 다른 정책이거나 모르는 알고리즘일 때.
        """
        checkpoint = Path(checkpoint)
        run = load_run(checkpoint.parents[1])
        if run.env_version != ENV_VERSION:
            raise ValueError(
                f"{run.run_id}: ENV_VERSION이 다릅니다 (정책 {run.env_version}, 지금 {ENV_VERSION})"
            )
        self.run = run.path.name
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
        self.episodes = self.successes = 0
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
            self._pause = max(1, round(PAUSE_AFTER_EPISODE_SEC / self.period))

    def _step_single(self) -> tuple[bool, bool]:
        action, _ = self._policy.predict(self._obs, deterministic=True)
        self._obs, _, terminated, truncated, info = self.env.step(action)
        return terminated or truncated, bool(info["is_success"])

    def _step_multi(self) -> tuple[bool, bool]:
        actions, _ = self._policy.act(self._obs, deterministic=True)
        self._obs, _, terminations, truncations, infos = self.env.step(actions)
        agent = AGENTS[0]
        return (
            terminations[agent] or truncations[agent],
            bool(infos[agent]["is_success"]),
        )
