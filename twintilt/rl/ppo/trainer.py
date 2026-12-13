"""단일 정책 PPO 학습 (Stable-Baselines3). MAPPO의 `MappoTrainer`와 같은 순서로 기록·평가·저장한다.

- 기록: B의 `RunLoggerCallback`(에피소드 태그) + 업데이트마다 손실 태그 (twintilt.rl.logger.Tags)
- 평가: `eval_every_steps`마다, 그리고 마지막에 결정적 평가. 가장 좋으면 best.zip
- 저장: 업데이트마다 last.zip, `checkpoint_every_steps`마다 step_<N>.zip.
  체크포인트 옆 <이름>.json에 설정, ENV_VERSION, step, 최고 평가 결과를 남긴다
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from twintilt.envs import ENV_VERSION
from twintilt.envs.env_single import MazeTiltSingleEnv
from twintilt.rl.logger import RunLogger, RunLoggerCallback, Tags
from twintilt.rl.mappo.evaluate import EvalResult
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
    ) -> None:
        self.config = config
        self.logger = logger
        self.seed = seed
        self.device = device
        torch.set_num_threads(config.torch_threads)
        vec_cls = SubprocVecEnv if config.subproc_env else DummyVecEnv
        self.vec_env = vec_cls([env_fn] * config.n_envs)
        self.eval_env = env_fn()
        self.model = PPO(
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

    def _crossed(self, previous: int, every: int) -> bool:
        return self.global_step // every > previous // every

    def run_evaluation(self) -> EvalResult:
        """결정적 평가를 기록하고, 가장 좋으면 best.zip을 저장한다."""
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
            "global_step": self.global_step,
            "seed": self.seed,
            "best": None if self.best is None else vars(self.best),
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
        saved, current = meta["config"], self.config.to_dict()
        different = sorted(
            k for k in current if k not in RESUMABLE_KEYS and saved.get(k) != current[k]
        )
        if different:
            raise ValueError(f"체크포인트와 학습 설정이 다릅니다: {different}")
        self.model = PPO.load(path, env=self.vec_env, device=self.device)
        self.best = None if meta["best"] is None else EvalResult(**meta["best"])
        self._resumed = True

    def close(self) -> None:
        self.vec_env.close()
        self.eval_env.close()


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
        return True

    def _on_training_end(self) -> None:
        self.trainer._after_update()
