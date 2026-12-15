"""랜덤화를 넣기 전 `MazeTiltCore`의 궤적을 저장한다 (끄면 완전히 같다는 시험의 기준).

고정 seed로 미로 2개 × 에피소드 3개 × 최대 300스텝의 관측·보상·info를 npz로 쓴다.
기준을 다시 만들면 환경이 바뀐 것이므로 ENV_VERSION과 함께 검토한다.
실행: python tests/data/make_core_baseline.py
"""

from pathlib import Path

import numpy as np

from twintilt.envs.core import REPO_ROOT, InfoKeys, MazeTiltCore

OUT = Path(__file__).with_name("core_baseline.npz")
MAZES = ["curriculum_2_l.yaml", "real.yaml"]
EPISODES = 3
MAX_STEPS = 300


def record() -> dict[str, np.ndarray]:
    out: dict[str, list] = {
        k: [] for k in ("obs", "reward", "ball", "path", "tilt", "speed")
    }
    for name in MAZES:
        core = MazeTiltCore(REPO_ROOT / "configs" / "mazes" / name)
        rng = np.random.default_rng(1234)
        act_rng = np.random.default_rng(99)
        for _ in range(EPISODES):
            obs, info = core.reset(rng)
            out["obs"].append(obs)
            out["ball"].append(info[InfoKeys.BALL_POS_M])
            out["path"].append(info[InfoKeys.PATH_DIST_M])
            out["tilt"].append(info[InfoKeys.TILT_TARGET_RAD])
            out["reward"].append(0.0)
            out["speed"].append(np.nan)
            for _ in range(MAX_STEPS):
                res = core.step(act_rng.uniform(-1, 1, size=4))
                info = res.info
                out["obs"].append(res.obs)
                out["reward"].append(res.reward.total)
                out["ball"].append(info[InfoKeys.BALL_POS_M])
                out["path"].append(info[InfoKeys.PATH_DIST_M])
                out["tilt"].append(info[InfoKeys.TILT_TARGET_RAD])
                v = info[InfoKeys.EXIT_ENTRY_SPEED_MPS]
                out["speed"].append(np.nan if v is None else v)
                if res.terminated or res.truncated:
                    break
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


if __name__ == "__main__":
    data = record()
    np.savez_compressed(OUT, **data)
    print(OUT, {k: v.shape for k, v in data.items()})
