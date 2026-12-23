"""MAPPO 학습 루프: 수집 → GAE → PPO clip 업데이트 → 기록 → 평가·체크포인트."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from twintilt.envs import ENV_VERSION
from twintilt.envs.env_multi import AGENTS, MazeTiltMultiEnv
from twintilt.rl.curriculum import CurriculumScheduler, episode_result
from twintilt.rl.logger import MappoLoggerAdapter, RunLogger, Tags
from twintilt.rl.mappo.buffer import RolloutBuffer
from twintilt.rl.mappo.config import MappoConfig
from twintilt.rl.mappo.critic_input import make_critic_input
from twintilt.rl.mappo.evaluate import EvalResult, evaluate
from twintilt.rl.mappo.networks import CentralCritic
from twintilt.rl.mappo.normalization import RunningMeanStd
from twintilt.rl.mappo.policy import MultiAgentPolicy
from twintilt.rl.mappo.vec_env import SerialVecEnv

CHECKPOINT_DIR = "checkpoints"
LAST_CHECKPOINT = "last.pt"
BEST_CHECKPOINT = "best.pt"
# 이어서 학습할 때 바꿔도 되는 설정. 나머지는 체크포인트와 같아야 한다
RESUMABLE_KEYS = {
    "total_steps",
    "eval_every_steps",
    "eval_episodes",
    "prior_stage_eval_episodes",
    "best_min_prior_success",
    "select_seed_offset",
    "checkpoint_every_steps",
    "torch_threads",
}


class MappoTrainer:
    """학습 상태(네트워크, 옵티마이저, 정규화 통계, step 수)를 갖는다.

    환경 시드는 seed * 1000 + 환경 번호라서 시드 0·1·2 실행이 서로 겹치지 않는다.
    """

    def __init__(
        self,
        config: MappoConfig,
        env_fn: Callable[[], MazeTiltMultiEnv],
        logger: RunLogger,
        seed: int,
        device: str = "cpu",
        eval_env_fn: Callable[[], MazeTiltMultiEnv] | None = None,
        curriculum: CurriculumScheduler | None = None,
        randomize: dict[str, Any] | None = None,
        prior_eval_env_fns: Mapping[int, Callable[[], MazeTiltMultiEnv]] | None = None,
    ) -> None:
        """
        Args:
            env_fn: 학습 환경을 만드는 함수. 커리큘럼을 쓰면 CurriculumMultiEnv를 돌려준다.
            eval_env_fn: 평가 환경. None이면 env_fn.
            curriculum: 커리큘럼 스케줄러. None이면 env_fn의 미로 하나로 학습한다.
            randomize: 학습 환경의 도메인 랜덤화 설정(`RandomizationConfig.to_dict()`). 끄면 None.
                체크포인트에 기록하고, 이어 학습할 때 다르면 거절한다. 환경은 env_fn이 만든다.
            prior_eval_env_fns: 앞 단계 번호 → 그 단계 평가 환경을 만드는 함수. 주면 평가마다 앞 단계도
                평가해, 성공률이 `best_min_prior_success` 아래인 체크포인트는 best로 고르지 않는다
                (모두 아래이면 기존 기준). None이면 앞 단계를 평가하지 않는다.
        """
        self.config = config
        self.randomize = randomize
        self.curriculum = curriculum
        self.logger = logger
        self.seed = seed
        self.device = device
        torch.set_num_threads(config.torch_threads)
        torch.manual_seed(seed)
        self._noise = torch.Generator().manual_seed(seed)
        self._rng = np.random.default_rng(seed)

        self.critic_input = make_critic_input(config.critic_input)
        self.policy = MultiAgentPolicy(
            config.share_actor, config.hidden_sizes, config.log_std_init
        ).to(device)
        self.critic = CentralCritic(self.critic_input.dim, config.hidden_sizes).to(
            device
        )
        self.value_norm = RunningMeanStd().to(device) if config.value_norm else None
        self.optimizer = torch.optim.Adam(
            [*self.policy.parameters(), *self.critic.parameters()],
            lr=config.lr,
            eps=1e-5,
        )
        self.buffer = RolloutBuffer(
            config.n_steps, config.n_envs, self.critic_input.dim, device
        )
        self.vec_env = SerialVecEnv(env_fn, config.n_envs, base_seed=seed * 1000)
        self.eval_env = (eval_env_fn or env_fn)()
        self.prior_eval_envs = {
            stage: make() for stage, make in (prior_eval_env_fns or {}).items()
        }
        self._adapter = MappoLoggerAdapter(logger)
        self.global_step = 0
        self.best: EvalResult | None = None
        self._obs, self._state = self.vec_env.reset()

    @property
    def checkpoint_dir(self) -> Path:
        return self.logger.run_dir.path / CHECKPOINT_DIR

    # ── 학습 ────────────────────────────────────────────────────

    def train(
        self, progress: Callable[[int, EvalResult | None], None] | None = None
    ) -> EvalResult:
        """global_step이 total_steps에 닿을 때까지 학습한다.

        Args:
            progress: 업데이트마다 (global_step, 이번에 평가했으면 그 결과)를 받는다.

        Returns:
            마지막 평가 결과.
        """
        result = None
        while self.global_step < self.config.total_steps:
            previous = self.global_step
            self.collect()
            if self.curriculum is not None:
                self.log_curriculum(self.global_step)
            for tag, value in self.update().items():
                self.logger.log_scalar(tag, value, self.global_step)
            finished = self.global_step >= self.config.total_steps
            result = None
            if finished or self._crossed(previous, self.config.eval_every_steps):
                result = self.run_evaluation()
            if self._crossed(previous, self.config.checkpoint_every_steps):
                self.save(self.checkpoint_dir / f"step_{self.global_step}.pt")
            self.save(self.checkpoint_dir / LAST_CHECKPOINT)
            self.logger.flush()
            if progress is not None:
                progress(self.global_step, result)
        return result if result is not None else self.run_evaluation()

    def _crossed(self, previous: int, every: int) -> bool:
        return self.global_step // every > previous // every

    def collect(self) -> None:
        """환경마다 n_steps만큼 모으고 GAE를 계산한다."""
        buffer = self.buffer
        done_values: list[tuple[int, np.ndarray, torch.Tensor]] = []
        for t in range(self.config.n_steps):
            obs = self._tensor(self._obs)
            critic_obs = self._tensor(self.critic_input(self._obs, self._state))
            with torch.no_grad():
                actions, log_probs = self.policy.sample(obs, generator=self._noise)
                buffer.values[t] = self._value(critic_obs)
            buffer.obs[t] = obs
            buffer.critic_obs[t] = critic_obs
            buffer.actions[t] = actions
            buffer.log_probs[t] = log_probs

            step = self.vec_env.step(actions.cpu().numpy())
            self.global_step += self.config.n_envs
            done = step.terminated | step.truncated
            buffer.rewards[t] = self._tensor(step.rewards)
            buffer.terminated[t] = self._tensor(step.terminated.astype(np.float32))
            buffer.done[t] = self._tensor(done.astype(np.float32))
            if done.any():
                final = self.critic_input(step.final_obs[done], step.final_state[done])
                with torch.no_grad():
                    done_values.append((t, done, self._value(self._tensor(final))))
            for env_index, (infos, terms, truncs) in enumerate(step.results):
                self._adapter.on_step(infos, terms, truncs, self.global_step, env_index)
                if done[env_index]:
                    self._on_episode_end(infos[AGENTS[0]])
            self._obs, self._state = step.obs, step.state

        with torch.no_grad():
            last = self._value(self._tensor(self.critic_input(self._obs, self._state)))
        buffer.next_values[:-1] = buffer.values[1:]
        buffer.next_values[-1] = last
        for t, done, values in done_values:
            buffer.next_values[t, torch.as_tensor(done, device=self.device)] = values
        buffer.finish(self.config.gamma, self.config.gae_lambda)

    def _on_episode_end(self, info: dict[str, Any]) -> None:
        """끝난 에피소드를 커리큘럼에 넘긴다. 레벨이 오르면 학습 환경의 레벨을 바꾼다."""
        if self.curriculum is None:
            return
        if self.curriculum.on_episode_end(*episode_result(info)):
            self.vec_env.set_level(self.curriculum.level_index)
            self.log_curriculum(self.global_step)
            print(
                f"커리큘럼: step {self.global_step} → "
                f"레벨 {self.curriculum.level_index} ({self.curriculum.level.label})",
                flush=True,
            )

    def log_curriculum(self, step: int) -> None:
        cur = self.curriculum
        self.logger.log_scalar(Tags.CURRICULUM_LEVEL, cur.level_index, step)
        self.logger.log_scalar(Tags.CURRICULUM_STAGE, cur.level.stage, step)
        self.logger.log_scalar(
            Tags.CURRICULUM_START_FRACTION, cur.level.start_fraction, step
        )
        if cur.episodes_at_level:
            self.logger.log_scalar(
                Tags.CURRICULUM_LEVEL_SUCCESS_RATE, cur.success_rate, step
            )

    def update(self) -> dict[str, float]:
        """모은 표본으로 epochs × num_minibatches번 갱신한다. 반환: 손실 태그 → 평균값."""
        config = self.config
        progress = min(1.0, self.global_step / config.total_steps)
        lr = config.lr * (1.0 - (1.0 - config.lr_final_fraction) * progress)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        if self.value_norm is not None:
            self.value_norm.update(self.buffer.returns)
        totals = dict.fromkeys(
            (Tags.LOSS_POLICY, Tags.LOSS_VALUE, Tags.LOSS_ENTROPY), 0.0
        )
        count = 0
        for _ in range(config.epochs):
            for batch in self.buffer.minibatches(config.num_minibatches, self._rng):
                advantages = batch["advantages"]
                advantages = (advantages - advantages.mean()) / (
                    advantages.std() + 1e-8
                )
                log_probs, entropy, mean = self.policy.evaluate_actions_with_mean(
                    batch["obs"], batch["actions"]
                )
                ratio = torch.exp(log_probs - batch["log_probs"])
                advantages = advantages[:, None]  # 팀 이득을 두 에이전트가 함께 쓴다
                clipped = ratio.clamp(1 - config.clip_range, 1 + config.clip_range)
                policy_loss = -torch.min(
                    ratio * advantages, clipped * advantages
                ).mean()

                target = batch["returns"]
                if self.value_norm is not None:
                    target = self.value_norm.normalize(target)
                value_loss = nn.functional.mse_loss(
                    self.critic(batch["critic_obs"]), target
                )
                entropy_mean = entropy.mean()
                loss = (
                    policy_loss
                    + config.vf_coef * value_loss
                    - config.ent_coef * entropy_mean
                )
                if config.action_bound_coef > 0:
                    # 평균이 [-1, 1] 밖으로 나간 만큼만 감점한다 (안쪽은 0)
                    excess = (mean.abs() - 1.0).clamp(min=0.0)
                    loss = loss + config.action_bound_coef * (excess**2).mean()
                self.optimizer.zero_grad()
                loss.backward()
                # actor와 critic은 따로 자른다. critic 기울기가 커도 actor 갱신이 줄지 않게
                for module in (self.policy, self.critic):
                    nn.utils.clip_grad_norm_(module.parameters(), config.max_grad_norm)
                self.optimizer.step()

                totals[Tags.LOSS_POLICY] += policy_loss.item()
                totals[Tags.LOSS_VALUE] += value_loss.item()
                totals[Tags.LOSS_ENTROPY] += entropy_mean.item()
                count += 1
        return {tag: value / count for tag, value in totals.items()}

    def run_evaluation(self) -> EvalResult:
        """결정적 평가를 기록하고, 가장 좋으면 best.pt를 저장한다.

        앞 단계 평가가 있으면 그 성공률 중 가장 낮은 값이 `best_min_prior_success` 이상일 때만
        조건을 채운 것으로 본다. 채운 체크포인트가 하나라도 있으면 그중에서 best를 고른다.
        """
        result = evaluate(
            self.policy, self.eval_env, self.config.eval_episodes, self.config.eval_seed
        )
        step = self.global_step
        self.logger.log_scalar(Tags.EVAL_SUCCESS_RATE, result.success_rate, step)
        if not math.isnan(result.mean_time_sec):
            self.logger.log_scalar(Tags.EVAL_MEAN_TIME_SEC, result.mean_time_sec, step)
        if self.prior_eval_envs:
            prior = {}
            for stage, env in self.prior_eval_envs.items():
                prior[stage] = evaluate(
                    self.policy,
                    env,
                    self.config.prior_stage_eval_episodes,
                    self.config.eval_seed,
                ).success_rate
                self.logger.log_scalar(
                    Tags.eval_prior_success_rate(stage), prior[stage], step
                )
            lowest = min(prior.values())
            result = dataclasses.replace(
                result,
                prior_min_success=lowest,
                qualified=lowest >= self.config.best_min_prior_success,
            )
        if result.is_better_than(self.best):
            self.best = result
            self.save(self.checkpoint_dir / BEST_CHECKPOINT)
        return result

    # ── 저장 ────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data: dict[str, Any] = {
            "policy": self.policy.state_dict(),
            "critic": self.critic.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "value_norm": None
            if self.value_norm is None
            else self.value_norm.state_dict(),
            "config": self.config.to_dict(),
            "env_version": ENV_VERSION,
            "randomize": self.randomize,
            "global_step": self.global_step,
            "seed": self.seed,
            "best": None if self.best is None else vars(self.best),
            "rng": {
                "noise": self._noise.get_state(),
                "minibatch": self._rng.bit_generator.state,
                "envs": self.vec_env.rng_states(),
            },
            "curriculum": None
            if self.curriculum is None
            else self.curriculum.state_dict(),
        }
        # 쓰다가 끊겨도 이전 파일이 남게 임시 파일에 쓰고 바꾼다
        temp = path.with_suffix(".tmp")
        torch.save(data, temp)
        temp.replace(path)

    def load(self, path: str | Path) -> None:
        """이어서 학습하려고 불러온다. 진행 중이던 에피소드는 버리고 새로 시작한다.

        Raises:
            ValueError: ENV_VERSION, 학습 설정, 커리큘럼 사용 여부가 체크포인트와 다를 때.
        """
        data = load_checkpoint(path, self.device)
        if data.get("randomize") != self.randomize:
            raise ValueError(
                "도메인 랜덤화 조건이 다릅니다: "
                f"체크포인트 {data.get('randomize')}, 지금 {self.randomize}"
            )
        saved, current = data["config"], self.config.to_dict()
        different = sorted(
            k for k in current if k not in RESUMABLE_KEYS and saved.get(k) != current[k]
        )
        if different:
            raise ValueError(f"체크포인트와 설정이 다릅니다: {different}")
        if (data.get("curriculum") is None) != (self.curriculum is None):
            raise ValueError("체크포인트와 커리큘럼 사용 여부가 다릅니다")
        self.policy.load_state_dict(data["policy"])
        self.critic.load_state_dict(data["critic"])
        self.optimizer.load_state_dict(data["optimizer"])
        if self.value_norm is not None:
            self.value_norm.load_state_dict(data["value_norm"])
        self.global_step = int(data["global_step"])
        self.best = None if data["best"] is None else EvalResult(**data["best"])
        self._noise.set_state(data["rng"]["noise"].cpu())
        self._rng.bit_generator.state = data["rng"]["minibatch"]
        self.vec_env.set_rng_states(data["rng"]["envs"])
        if self.curriculum is not None:
            self.curriculum.load_state_dict(data["curriculum"])
            self.vec_env.set_level(self.curriculum.level_index)
        self._obs, self._state = self.vec_env.reset(reseed=False)

    def close(self) -> None:
        self.vec_env.close()
        self.eval_env.close()

    # ── 내부 ────────────────────────────────────────────────────

    def _tensor(self, array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(array, dtype=torch.float32, device=self.device)

    def _value(self, critic_obs: torch.Tensor) -> torch.Tensor:
        """정규화를 푼 가치."""
        value = self.critic(critic_obs)
        if self.value_norm is not None:
            value = self.value_norm.denormalize(value)
        return value


def load_checkpoint(path: str | Path, device: str = "cpu") -> dict[str, Any]:
    """체크포인트 dict. 다른 ENV_VERSION의 것은 거절한다."""
    data = torch.load(path, map_location=device, weights_only=False)
    if data["env_version"] != ENV_VERSION:
        raise ValueError(
            f"ENV_VERSION이 다릅니다: 체크포인트 {data['env_version']}, 지금 {ENV_VERSION}"
        )
    return data
