"""단일 정책 PPO 학습 (Stable-Baselines3). MAPPO의 `MappoTrainer`와 같은 순서로 기록·평가·저장한다.

- 기록: B의 `RunLoggerCallback`(에피소드 태그) + 업데이트마다 손실 태그 (twintilt.rl.logger.Tags)
- 평가: `eval_every_steps`마다, 그리고 마지막에 결정적 평가. 가장 좋으면 best.zip.
  커리큘럼에서는 앞 단계도 평가해, 앞 단계를 잊은 체크포인트를 best에서 뒤로 미룬다
- 커리큘럼(선택): 끝난 에피소드를 `CurriculumScheduler`에 넘기고, 레벨이 오르면
  모든 학습 환경(`CurriculumEnv`)의 레벨을 바꾼다. 평가 환경은 마지막 레벨에 고정한다
- 저장: 업데이트마다 last.zip, `checkpoint_every_steps`마다 step_<N>.zip.
  체크포인트 옆 <이름>.json에 설정, ENV_VERSION, step, 최고 평가 결과를 남긴다
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from twintilt.envs import ENV_VERSION
from twintilt.envs.env_single import MazeTiltSingleEnv
from twintilt.rl.curriculum import LEVEL_KEY, CurriculumScheduler, episode_result
from twintilt.rl.logger import RunLogger, RunLoggerCallback, Tags
from twintilt.rl.mappo.evaluate import EvalResult
from twintilt.rl.ppo.bounded_ppo import BoundedPPO
from twintilt.rl.ppo.config import PpoConfig
from twintilt.rl.ppo.evaluate import evaluate

CHECKPOINT_DIR = "checkpoints"
LAST_CHECKPOINT = "last.zip"
BEST_CHECKPOINT = "best.zip"
# 이어서 학습할 때 바꿔도 되는 설정. 나머지는 체크포인트와 같아야 한다
RESUMABLE_KEYS = {
    "total_steps",
    "subproc_env",
    "eval_every_steps",
    "eval_episodes",
    "prior_stage_eval_episodes",
    "best_min_prior_success",
    "select_seed_offset",
    "checkpoint_every_steps",
    "torch_threads",
}
# SB3가 train()에서 남기는 손실 값 → 우리 태그. entropy_loss는 음수 엔트로피라 부호를 바꾼다
SB3_LOSS_KEYS = (
    ("train/policy_gradient_loss", Tags.LOSS_POLICY, 1.0),
    ("train/value_loss", Tags.LOSS_VALUE, 1.0),
    ("train/entropy_loss", Tags.LOSS_ENTROPY, -1.0),
)

Progress = Callable[[int, "EvalResult | None"], None]


class PpoTrainer:
    """SB3 PPO 모델, 병렬 환경, 평가 환경을 갖는다.

    환경 시드는 seed * 1000 + 환경 번호라서 시드 0·1·2 실행이 서로 겹치지 않는다 (MAPPO와 같다).
    """

    def __init__(
        self,
        config: PpoConfig,
        env_fn: Callable[[], MazeTiltSingleEnv],
        logger: RunLogger,
        seed: int,
        device: str = "cpu",
        eval_env_fn: Callable[[], MazeTiltSingleEnv] | None = None,
        curriculum: CurriculumScheduler | None = None,
        randomize: dict[str, Any] | None = None,
        prior_eval_env_fns: Mapping[int, Callable[[], MazeTiltSingleEnv]] | None = None,
    ) -> None:
        """
        Args:
            env_fn: 학습 환경을 만드는 함수. 커리큘럼을 쓰면 CurriculumEnv를 돌려준다.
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
        vec_cls = SubprocVecEnv if config.subproc_env else DummyVecEnv
        self.vec_env = vec_cls([env_fn] * config.n_envs)
        self.eval_env = (eval_env_fn or env_fn)()
        self.prior_eval_envs = {
            stage: make() for stage, make in (prior_eval_env_fns or {}).items()
        }
        self.model = BoundedPPO(
            "MlpPolicy",
            self.vec_env,
            learning_rate=config.lr,
            n_steps=config.n_steps,
            batch_size=config.batch_size,
            n_epochs=config.epochs,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
            clip_range=config.clip_range,
            ent_coef=config.ent_coef,
            action_bound_coef=config.action_bound_coef,
            vf_coef=config.vf_coef,
            max_grad_norm=config.max_grad_norm,
            policy_kwargs={
                "net_arch": {
                    "pi": list(config.hidden_sizes),
                    "vf": list(config.hidden_sizes),
                },
                "activation_fn": torch.nn.Tanh,
                "log_std_init": config.log_std_init,
            },
            seed=seed,
            device=device,
            verbose=0,
        )
        # PPO(seed=)는 환경에 seed + 번호를 준다. 다음 reset에 쓰일 시드를 MAPPO와 같은 규칙으로 바꾼다
        self.vec_env.seed(seed * 1000)
        self.best: EvalResult | None = None
        self._resumed = False
        self._previous_step = 0
        self._last_result: EvalResult | None = None
        self._progress: Progress | None = None

    @property
    def checkpoint_dir(self) -> Path:
        return self.logger.run_dir.path / CHECKPOINT_DIR

    @property
    def global_step(self) -> int:
        return int(self.model.num_timesteps)

    # ── 학습 ────────────────────────────────────────────────────

    def train(self, progress: Progress | None = None) -> EvalResult:
        """global_step이 total_steps에 닿을 때까지 학습한다.

        Args:
            progress: 업데이트마다 (global_step, 이번에 평가했으면 그 결과)를 받는다.

        Returns:
            마지막 평가 결과.
        """
        self._progress = progress
        self._previous_step = self.global_step
        self._last_result = None
        remaining = self.config.total_steps - self.global_step
        if remaining > 0:
            self.model.learn(
                total_timesteps=remaining,
                callback=CallbackList([RunLoggerCallback(self.logger), _Hook(self)]),
                reset_num_timesteps=not self._resumed,
            )
        result = self._last_result
        return result if result is not None else self.run_evaluation()

    def _after_update(self) -> None:
        """업데이트 한 번이 끝난 뒤: 손실 기록, 평가, 저장. SB3 콜백(_Hook)이 부른다."""
        step = self.global_step
        previous = self._previous_step
        if step == previous:  # 첫 롤아웃 전에는 아직 업데이트가 없다
            return
        if self.curriculum is not None:
            self.log_curriculum(step)
        values = self.model.logger.name_to_value
        for key, tag, sign in SB3_LOSS_KEYS:
            if key in values:
                self.logger.log_scalar(tag, sign * float(values[key]), step)
        finished = step >= self.config.total_steps
        result = None
        if finished or self._crossed(previous, self.config.eval_every_steps):
            result = self.run_evaluation()
        if self._crossed(previous, self.config.checkpoint_every_steps):
            self.save(self.checkpoint_dir / f"step_{step}.zip")
        self.save(self.checkpoint_dir / LAST_CHECKPOINT)
        self.logger.flush()
        self._previous_step = step
        self._last_result = result
        if self._progress is not None:
            self._progress(step, result)

    def _on_episodes_end(self, infos, dones) -> None:
        """끝난 에피소드를 커리큘럼에 넘긴다. 레벨이 오르면 학습 환경의 레벨을 바꾼다."""
        if self.curriculum is None:
            return
        for info, done in zip(infos, dones, strict=True):
            if not (done and LEVEL_KEY in info):
                continue
            if self.curriculum.on_episode_end(*episode_result(info)):
                self.vec_env.env_method("set_level", self.curriculum.level_index)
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

    def _crossed(self, previous: int, every: int) -> bool:
        return self.global_step // every > previous // every

    def run_evaluation(self) -> EvalResult:
        """결정적 평가를 기록하고, 가장 좋으면 best.zip을 저장한다.

        앞 단계 평가가 있으면 그 성공률 중 가장 낮은 값이 `best_min_prior_success` 이상일 때만
        조건을 채운 것으로 본다. 채운 체크포인트가 하나라도 있으면 그중에서 best를 고른다.
        """
        result = evaluate(
            self.model,
            self.eval_env,
            self.config.eval_episodes,
            self.config.eval_seed,
        )
        step = self.global_step
        self.logger.log_scalar(Tags.EVAL_SUCCESS_RATE, result.success_rate, step)
        if not math.isnan(result.mean_time_sec):
            self.logger.log_scalar(Tags.EVAL_MEAN_TIME_SEC, result.mean_time_sec, step)
        if self.prior_eval_envs:
            prior = {}
            for stage, env in self.prior_eval_envs.items():
                prior[stage] = evaluate(
                    self.model,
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
        """SB3 zip과 옆의 메타데이터 json을 쓴다."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "config": self.config.to_dict(),
            "env_version": ENV_VERSION,
            "randomize": self.randomize,
            "global_step": self.global_step,
            "seed": self.seed,
            "best": None if self.best is None else vars(self.best),
            "curriculum": None
            if self.curriculum is None
            else self.curriculum.state_dict(),
        }
        # 쓰다가 끊겨도 이전 파일이 남게 임시 파일에 쓰고 바꾼다.
        # 확장자가 있으면 SB3가 .zip을 덧붙이지 않는다
        temp = path.with_name(path.name + ".tmp")
        self.model.save(temp)
        temp.replace(path)
        meta_path = path.with_suffix(".json")
        meta_temp = meta_path.with_name(meta_path.name + ".tmp")
        meta_temp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        meta_temp.replace(meta_path)

    def load(self, path: str | Path) -> None:
        """이어서 학습하려고 불러온다. 진행 중이던 에피소드는 버리고 새로 시작한다.

        Raises:
            ValueError: ENV_VERSION이나 학습 설정이 체크포인트와 다를 때.
        """
        path = Path(path)
        meta = load_checkpoint_meta(path)
        if meta["env_version"] != ENV_VERSION:
            raise ValueError(
                f"ENV_VERSION이 다릅니다: 체크포인트 {meta['env_version']}, 지금 {ENV_VERSION}"
            )
        if meta.get("randomize") != self.randomize:
            raise ValueError(
                "도메인 랜덤화 조건이 다릅니다: "
                f"체크포인트 {meta.get('randomize')}, 지금 {self.randomize}"
            )
        saved, current = meta["config"], self.config.to_dict()
        different = sorted(
            k for k in current if k not in RESUMABLE_KEYS and saved.get(k) != current[k]
        )
        if different:
            raise ValueError(f"체크포인트와 학습 설정이 다릅니다: {different}")
        self.model = BoundedPPO.load(path, env=self.vec_env, device=self.device)
        self.best = None if meta["best"] is None else EvalResult(**meta["best"])
        if self.curriculum is not None:
            if meta.get("curriculum") is None:
                raise ValueError("커리큘럼 없이 학습한 체크포인트다")
            self.curriculum.load_state_dict(meta["curriculum"])
            self.vec_env.env_method("set_level", self.curriculum.level_index)
        self._resumed = True

    def close(self) -> None:
        self.vec_env.close()
        self.eval_env.close()
        for env in self.prior_eval_envs.values():
            env.close()


def load_checkpoint_meta(path: str | Path) -> dict[str, Any]:
    """체크포인트(<이름>.zip) 옆의 <이름>.json."""
    return json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))


class _Hook(BaseCallback):
    """업데이트가 끝날 때마다 PpoTrainer._after_update를 부른다.

    SB3 learn()은 롤아웃 수집 → 업데이트(train) → 다음 롤아웃 순서라, 다음 롤아웃 시작과
    학습 끝이 곧 "업데이트 직후"다. 이때 model.logger에 그 업데이트의 손실이 남아 있다.
    """

    def __init__(self, trainer: PpoTrainer) -> None:
        super().__init__()
        self.trainer = trainer

    def _on_rollout_start(self) -> None:
        self.trainer._after_update()

    def _on_step(self) -> bool:
        self.trainer._on_episodes_end(self.locals["infos"], self.locals["dones"])
        return True

    def _on_training_end(self) -> None:
        self.trainer._after_update()
