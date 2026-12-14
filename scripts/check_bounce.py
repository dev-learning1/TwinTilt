#!/usr/bin/env python3
"""벽 반발과 성공 속도 상한이 MAPPO 결과에 미치는 영향을 확인하는 실험 (docs/bounce_check.md).

벽 접촉 설정·물리 스텝·속도 상한을 메모리에서만 바꾼다. 모델 파일과 configs/는 고치지 않는다.

    python scripts/check_bounce.py measure
    python scripts/check_bounce.py eval <체크포인트> --stage 3 [--stiffness 8e4 --damping 50 --speed-cap 0.3]
    python scripts/check_bounce.py train --stage 3 --seed 0 --exp-id X-bouncy-stage3
"""

from __future__ import annotations

import argparse
import dataclasses
import math

import mujoco
import numpy as np
import torch

from twintilt.envs.core import ENV_YAML, REWARD_YAML, InfoKeys
from twintilt.envs.env_multi import AGENTS, MazeTiltMultiEnv
from twintilt.envs.obs import load_env_config
from twintilt.envs.reward import RewardConfig, load_reward_config
from twintilt.rl.logger import RunLogger, load_logger_config
from twintilt.rl.mappo.config import load_mappo_config
from twintilt.rl.mappo.evaluate import evaluate
from twintilt.rl.mappo.policy import MultiAgentPolicy
from twintilt.rl.mappo.trainer import BEST_CHECKPOINT, MappoTrainer, load_checkpoint
from twintilt.sim.maze_gen import curriculum_maze
from twintilt.sim.maze_model import REPO_ROOT, build_model, reset_ball

WALL_PREFIXES = ("outer_", "wall_")
EVAL_EPISODES = 100
EVAL_SEED = 20_000
# 처음 학습(G1)과 같은 단계별 학습량
TOTAL_STEPS = {1: 300_000, 2: 1_000_000, 3: 1_000_000}


def wall_geoms(model: mujoco.MjModel) -> set[int]:
    """외벽·내벽 geom id."""
    return {
        i
        for i in range(model.ngeom)
        if model.geom(i).name.split("/")[-1].startswith(WALL_PREFIXES)
    }


def apply_wall(
    model: mujoco.MjModel,
    stiffness: float | None,
    damping: float | None,
    timestep: float,
) -> None:
    """벽 접촉을 음수 solref(-강성, -감쇠)로 바꾼다. stiffness가 None이면 벽은 그대로 둔다."""
    model.opt.timestep = timestep
    if stiffness is None:
        return
    for i in wall_geoms(model):
        model.geom_solref[i] = (-stiffness, -damping)
        model.geom_priority[i] = 1  # 공의 설정과 섞이지 않게 벽 설정을 쓴다


class SpeedRecordingEnv(MazeTiltMultiEnv):
    """성공한 판의 출구 원 진입 속도 [m/s]를 `success_speeds`에 모은다."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.success_speeds: list[float] = []

    def step(self, actions):
        result = super().step(actions)
        if result[4][AGENTS[0]]["is_success"]:
            info = result[4][AGENTS[0]]
            self.success_speeds.append(float(info[InfoKeys.EXIT_ENTRY_SPEED_MPS]))
        return result


def make_reward_config(args: argparse.Namespace) -> RewardConfig:
    """reward.yaml에서 --smooth-coef(λ)만 바꾼 보상 설정. 평가 명령에는 λ가 없다."""
    config = load_reward_config(REWARD_YAML)
    smooth_coef = getattr(args, "smooth_coef", None)
    if smooth_coef is None:
        return config
    return dataclasses.replace(config, smooth_coef=smooth_coef)


def make_env(args: argparse.Namespace) -> SpeedRecordingEnv:
    config = load_env_config(ENV_YAML)
    config["episode"]["success_max_speed_mps"] = args.speed_cap
    env = SpeedRecordingEnv(
        curriculum_maze(args.stage), config, make_reward_config(args)
    )
    apply_wall(env.core.model, args.stiffness, args.damping, args.timestep)
    env.core.n_substeps = round(env.core.control_period_sec / args.timestep)
    return env


def report(path: str, args: argparse.Namespace) -> None:
    """체크포인트를 결정적 행동으로 평가해 한 줄로 출력한다."""
    data = load_checkpoint(path)
    config = data["config"]
    policy = MultiAgentPolicy(config["share_actor"], config["hidden_sizes"])
    policy.load_state_dict(data["policy"])
    env = make_env(args)
    result = evaluate(policy, env, EVAL_EPISODES, EVAL_SEED)
    speeds = env.success_speeds
    median = float(np.median(speeds)) if speeds else math.nan
    print(
        f"stage={args.stage} success={result.success_rate:.2f} "
        f"time={result.mean_time_sec:.2f}s speed_median={median:.2f} "
        f"speed_max={max(speeds, default=math.nan):.2f} "
        f"tilt_change={result.tilt_change_mean_deg:.2f}deg step={data['global_step']}"
    )
    env.close()


def bounce(
    stiffness: float | None, damping: float | None, speed: float, timestep: float
) -> tuple[float, float]:
    """평평한 판에서 굴린 공이 벽에 부딪힐 때의 반발 계수와 파고든 깊이 [mm].

    speed는 처음 속도 [m/s]다. 미끄러지던 공이 구르기 시작하면서 벽에는 약 0.6배로 닿는다.
    """
    model = build_model(curriculum_maze(1))
    apply_wall(model, stiffness, damping, timestep)
    walls = wall_geoms(model)
    data = mujoco.MjData(model)
    reset_ball(model, data, (0.0, 0.0))
    for _ in range(round(0.2 / timestep)):
        mujoco.mj_step(model, data)
    ball = model.geom("ball").id
    data.joint("ball_free").qvel[:3] = (-speed, 0.0, 0.0)
    previous, incoming, depth = -speed, None, 0.0
    for _ in range(round(3.0 / timestep)):
        mujoco.mj_step(model, data)
        hits = [
            c
            for c in data.contact[: data.ncon]
            if ball in (c.geom1, c.geom2)
            and {c.geom1, c.geom2} & walls
            and abs(c.frame[0]) > 0.9  # X를 향한 벽
        ]
        velocity = data.joint("ball_free").qvel[0]
        if hits:
            incoming = -previous if incoming is None else incoming
            depth = max(depth, max(-c.dist for c in hits))
        elif incoming is not None:
            return float(velocity / incoming), depth * 1000
        previous = velocity
    return math.nan, depth * 1000


def measure(args: argparse.Namespace) -> None:
    print("(반발 계수 / 파고듦 mm), 처음 속도 0.3, 0.6, 1.1, 1.83 m/s")
    settings = ((None, None), (8e4, 130.0), (8e4, 50.0), (3e5, 250.0))
    for stiffness, damping in settings:
        values = [
            bounce(stiffness, damping, v, args.timestep) for v in (0.3, 0.6, 1.1, 1.83)
        ]
        name = "현재 모델" if stiffness is None else f"k={stiffness:g} b={damping:g}"
        print(f"{name:14s}", "  ".join(f"{e:.2f}/{d:.1f}" for e, d in values))


def evaluate_command(args: argparse.Namespace) -> None:
    report(args.checkpoint, args)


def train(args: argparse.Namespace) -> None:
    config = load_mappo_config(REPO_ROOT / "configs" / "mappo.yaml")
    config = dataclasses.replace(
        config, total_steps=args.total_steps or TOTAL_STEPS[args.stage]
    )
    env_config = load_env_config(ENV_YAML)
    env_config["episode"]["success_max_speed_mps"] = args.speed_cap
    run_config = {
        "stage": args.stage,
        "seed": args.seed,
        "mappo": config.to_dict(),
        "env": env_config,
        "reward": dataclasses.asdict(make_reward_config(args)),
        "experiment_override": {
            "wall_stiffness": args.stiffness,
            "wall_damping": args.damping,
            "timestep": args.timestep,
        },
    }
    logger_config = load_logger_config(REPO_ROOT / "configs" / "logger.yaml")
    with RunLogger(
        "mappo", args.exp_id, args.seed, run_config, root=args.root, **logger_config
    ) as logger:
        trainer = MappoTrainer(config, lambda: make_env(args), logger, args.seed)

        def progress(step, result) -> None:
            if result is not None:
                print(f"step {step} eval {result.success_rate:.2f}", flush=True)

        try:
            trainer.train(progress)
        finally:
            trainer.close()
    report(trainer.checkpoint_dir / BEST_CHECKPOINT, args)


def parse_args() -> argparse.Namespace:
    wall = argparse.ArgumentParser(add_help=False)
    wall.add_argument(
        "--stiffness", type=float, default=8e4, help="0이면 현재 모델의 벽"
    )
    wall.add_argument("--damping", type=float, default=50.0)
    wall.add_argument("--timestep", type=float, default=0.001, help="물리 스텝 [s]")
    case = argparse.ArgumentParser(add_help=False, parents=[wall])
    case.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    case.add_argument("--speed-cap", type=float, default=0.3, help="0이면 상한 없음")

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("measure", help="벽 반발 계수 측정")
    p.add_argument("--timestep", type=float, default=0.001)
    p.set_defaults(run=measure)
    p = commands.add_parser("eval", parents=[case], help="학습된 정책 평가")
    p.add_argument("checkpoint")
    p.set_defaults(run=evaluate_command)
    p = commands.add_parser("train", parents=[case], help="바꾼 조건에서 재학습")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exp-id", required=True)
    p.add_argument("--total-steps", type=int)
    p.add_argument(
        "--smooth-coef", type=float, help="부드러움 감점 λ (reward.yaml 대신)"
    )
    p.add_argument("--root", default=REPO_ROOT / "runs" / "experiment_bouncy")
    p.set_defaults(run=train)
    args = parser.parse_args()
    for name in ("stiffness", "speed_cap"):
        if getattr(args, name, None) == 0:
            setattr(args, name, None)
    return args


def main() -> None:
    torch.set_num_threads(1)
    args = parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
