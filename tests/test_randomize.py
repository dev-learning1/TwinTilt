"""도메인 랜덤화 1단계 (질량·마찰·카메라 노이즈·관측 지연) 시험. docs/domain_randomization.md 4절."""

import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest

from twintilt.envs.core import REPO_ROOT, InfoKeys, MazeTiltCore
from twintilt.envs.randomize import (
    TAG_EPISODE,
    TAG_STEP_NOISE,
    ActuatorResponse,
    RandomizationConfig,
    derive_rng,
    load_randomize_config,
)

MAZE = REPO_ROOT / "configs" / "mazes" / "curriculum_2_l.yaml"
DATA = Path(__file__).parent / "data"


def only(**items) -> RandomizationConfig:
    """주어진 항목만 켠 설정."""
    return RandomizationConfig(**items)


def drive(core: MazeTiltCore, seed: int, episodes: int, steps: int, act_seed=7):
    """reset과 step을 반복하며 (관측, 보상 합, 참값 거리) 기록을 모은다."""
    rng = np.random.default_rng(seed)
    act = np.random.default_rng(act_seed)
    records = []
    for _ in range(episodes):
        obs, info = core.reset(rng)
        rec = {"reset": (obs, info), "steps": []}
        for _ in range(steps):
            res = core.step(act.uniform(-1, 1, size=4))
            rec["steps"].append(res)
            if res.terminated or res.truncated:
                break
        records.append(rec)
    return records


def test_off_matches_saved_baseline():
    """끄면 랜덤화 도입 전 궤적과 비트 단위로 같다 (tests/data/core_baseline.npz)."""
    spec = importlib.util.spec_from_file_location(
        "make_core_baseline", DATA / "make_core_baseline.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    now = module.record()
    saved = np.load(DATA / "core_baseline.npz")
    assert set(now) == set(saved.files)
    for key in now:
        assert np.array_equal(now[key], saved[key], equal_nan=True), key


def test_all_items_null_is_same_as_off():
    """켰지만 모든 항목이 null이면 꺼진 것과 관측·보상이 같다 (노이즈·지연 없음)."""
    off = drive(MazeTiltCore(MAZE), 3, 2, 60)
    on = drive(MazeTiltCore(MAZE, randomize=only()), 3, 2, 60)
    for a, b in zip(off, on, strict=True):
        assert np.array_equal(a["reset"][0], b["reset"][0])
        for x, y in zip(a["steps"], b["steps"], strict=True):
            assert np.array_equal(x.obs, y.obs)
            assert x.reward.total == y.reward.total


def test_same_seed_same_values():
    cfg = load_randomize_config()
    a = drive(MazeTiltCore(MAZE, randomize=cfg), 5, 4, 10)
    b = drive(MazeTiltCore(MAZE, randomize=cfg), 5, 4, 10)
    for x, y in zip(a, b, strict=True):
        assert (
            x["reset"][1][InfoKeys.RANDOMIZATION]
            == y["reset"][1][InfoKeys.RANDOMIZATION]
        )
        for s, t in zip(x["steps"], y["steps"], strict=True):
            assert np.array_equal(s.obs, t.obs)


def test_episode_values_do_not_depend_on_episode_length():
    """같은 seed의 n번째 에피소드 값은 이전 에피소드가 몇 스텝이었든 같다."""
    cfg = load_randomize_config()
    values = []
    for steps in (3, 40):
        recs = drive(MazeTiltCore(MAZE, randomize=cfg), 11, 5, steps)
        values.append([r["reset"][1][InfoKeys.RANDOMIZATION] for r in recs])
    assert values[0] == values[1]


def test_on_and_off_share_start_positions():
    """랜덤화를 켜고 꺼도 같은 seed면 모든 에피소드의 출발 위치가 같다."""
    cfg = load_randomize_config()
    off = drive(MazeTiltCore(MAZE), 21, 6, 5)
    on = drive(MazeTiltCore(MAZE, randomize=cfg), 21, 6, 5)
    for a, b in zip(off, on, strict=True):
        assert np.array_equal(
            a["reset"][1][InfoKeys.BALL_POS_M], b["reset"][1][InfoKeys.BALL_POS_M]
        )


def test_derive_rng_does_not_consume_and_is_independent():
    rng = np.random.default_rng(0)
    before = rng.bit_generator.state
    episode = derive_rng(rng, TAG_EPISODE)
    noise = derive_rng(rng, TAG_STEP_NOISE)
    assert rng.bit_generator.state == before
    # 원래 생성기가 곧 뽑을 숫자(출발 노이즈)와 다르다
    start = np.random.default_rng(0).uniform(size=8)
    drawn = episode.uniform(size=8)
    assert not np.any(np.isclose(drawn[:, None], start[None, :]))
    assert not np.array_equal(drawn, noise.uniform(size=8))


def test_neighbor_episodes_are_not_shifted_copies():
    """연속한 에피소드의 랜덤화 숫자열이 서로 밀린 같은 열이 아니다."""
    rng = np.random.default_rng(1)
    streams = []
    for _ in range(4):
        streams.append(derive_rng(rng, TAG_EPISODE).uniform(size=16))
        rng.uniform(-0.003, 0.003, size=2)  # reset의 출발 노이즈
    for a, b in itertools.pairwise(streams):
        for shift in range(6):
            assert not np.allclose(a[shift : shift + 8], b[:8])


def test_no_accumulation_over_100_resets():
    core = MazeTiltCore(MAZE, randomize=load_randomize_config())
    model = core.model
    mass0 = float(model.body_mass[model.body("ball").id])
    friction0 = model.geom_friction[core.randomizer._friction_ids].copy()
    rng = np.random.default_rng(0)
    cfg = core.randomize_config
    for _ in range(100):
        _, info = core.reset(rng)
        p = info[InfoKeys.RANDOMIZATION]
        assert cfg.ball_mass_scale[0] <= p["ball_mass_scale"] <= cfg.ball_mass_scale[1]
        assert (
            cfg.friction_roll_scale[0]
            <= p["friction_roll_scale"]
            <= cfg.friction_roll_scale[1]
        )
        assert model.body_mass[model.body("ball").id] == pytest.approx(
            mass0 * p["ball_mass_scale"]
        )
        expected = friction0.copy()
        expected[:, 0] *= p["friction_slide_scale"]
        expected[:, 2] *= p["friction_roll_scale"]
        assert np.allclose(model.geom_friction[core.randomizer._friction_ids], expected)
        # 비틀림은 곱하지 않는다
        assert np.array_equal(
            model.geom_friction[core.randomizer._friction_ids][:, 1], friction0[:, 1]
        )


def test_friction_applies_to_ball_floor_and_walls():
    core = MazeTiltCore(MAZE, randomize=only(friction_slide_scale=(2.0, 2.0)))
    core.reset(np.random.default_rng(0))
    m = core.model
    names = {m.geom(i).name for i in core.randomizer._friction_ids}
    assert {"ball", "board_floor"} <= names
    assert any(n.startswith("outer_") for n in names)
    assert any(n.startswith("wall_") for n in names)
    assert not any(n in names for n in ("handle_l", "exit_marker", "ground"))


def test_noise_and_delay_do_not_change_reward_or_truth():
    """노이즈·지연은 관측에만 들어간다. 보상·참값 거리·성공은 꺼진 환경과 같다."""
    off = drive(MazeTiltCore(MAZE), 4, 2, 120)
    cfg = only(camera_noise_m=0.002, obs_delay_steps=(1, 1))
    on = drive(MazeTiltCore(MAZE, randomize=cfg), 4, 2, 120)
    differs = False
    for a, b in zip(off, on, strict=True):
        assert len(a["steps"]) == len(b["steps"])
        for x, y in zip(a["steps"], b["steps"], strict=True):
            assert x.reward.total == y.reward.total
            assert x.info[InfoKeys.PATH_DIST_M] == y.info[InfoKeys.PATH_DIST_M]
            assert np.array_equal(
                x.info[InfoKeys.BALL_POS_M], y.info[InfoKeys.BALL_POS_M]
            )
            assert x.info[InfoKeys.IS_SUCCESS] == y.info[InfoKeys.IS_SUCCESS]
            differs |= not np.array_equal(x.obs, y.obs)
    assert differs


def test_camera_noise_is_bounded_and_changes_each_step():
    core = MazeTiltCore(MAZE, randomize=only(camera_noise_m=0.002))
    rng = np.random.default_rng(0)
    core.reset(rng)
    deltas = []
    for _ in range(50):
        pos = np.array([0.01, -0.02])
        seen = core.randomizer.camera(core._noise_rng, pos)
        deltas.append(seen - pos)
    deltas = np.array(deltas)
    assert np.all(np.abs(deltas) <= 0.002)
    assert deltas.std() > 0.0005  # 스텝마다 다른 값


def test_obs_delay_one_step_returns_previous_obs():
    off = drive(MazeTiltCore(MAZE), 8, 1, 30)[0]
    on = drive(MazeTiltCore(MAZE, randomize=only(obs_delay_steps=(1, 1))), 8, 1, 30)[0]
    assert np.array_equal(on["reset"][0], off["reset"][0])
    # 첫 스텝은 reset 관측이 나가고, 이후는 한 스텝 전 값
    assert np.array_equal(on["steps"][0].obs, off["reset"][0])
    for k in range(1, len(off["steps"])):
        assert np.array_equal(on["steps"][k].obs, off["steps"][k - 1].obs)


def test_delay_values_are_sampled_in_range():
    core = MazeTiltCore(MAZE, randomize=only(obs_delay_steps=(0, 1)))
    rng = np.random.default_rng(0)
    seen = {
        core.reset(rng)[1][InfoKeys.RANDOMIZATION]["obs_delay_steps"] for _ in range(60)
    }
    assert seen == {0, 1}


def test_maze_switch_rebinds_original_values():
    core = MazeTiltCore(MAZE, randomize=only(ball_mass_scale=(1.5, 1.5)))
    rng = np.random.default_rng(0)
    core.reset(rng)
    core.reset(rng, maze=REPO_ROOT / "configs" / "mazes" / "real.yaml")
    m = core.model
    assert m.body_mass[m.body("ball").id] == pytest.approx(core.randomizer._mass0 * 1.5)
    assert core.randomizer._mass0 == pytest.approx(core.maze.ball_mass_kg)


def test_config_roundtrip_and_validation():
    cfg = load_randomize_config()
    assert RandomizationConfig.from_dict(cfg.to_dict()) == cfg
    data = cfg.to_dict()
    data["episode"].pop("ball_mass_scale")
    with pytest.raises(ValueError):
        RandomizationConfig.from_dict(data)
    with pytest.raises(ValueError):
        RandomizationConfig(ball_mass_scale=(1.2, 0.8))
    with pytest.raises(ValueError):
        RandomizationConfig(obs_delay_steps=(0, 1.5))


# ── 2단계: 판 응답 (지연·최대 속도) ─────────────────────────────

DT = 0.001


def test_actuator_delay_in_physics_steps_and_zero_fill():
    act = ActuatorResponse()
    act.reset(delay_steps=100, max_rate_rad_per_sec=None, dt=DT)
    target = np.array([0.1, -0.2])
    out = [act.command(target).copy() for _ in range(150)]
    # reset 때 기록이 0이라 100 ms(100스텝) 동안은 수평, 그 뒤에 목표
    assert all(np.array_equal(o, [0.0, 0.0]) for o in out[:100])
    assert all(np.array_equal(o, target) for o in out[100:])


def test_actuator_rate_limit_is_per_axis():
    act = ActuatorResponse()
    rate = np.radians(15.0)
    act.reset(delay_steps=0, max_rate_rad_per_sec=rate, dt=DT)
    target = np.array([0.2, 0.01])  # 한 축만 크게, 다른 축은 작게
    prev = np.zeros(2)
    for _ in range(400):
        cur = act.command(target).copy()
        assert np.all(np.abs(cur - prev) <= rate * DT + 1e-15)
        prev = cur
    # 큰 축은 한계 속도로, 작은 축은 먼저 목표에 닿는다 (두 축을 합친 크기로 자르지 않는다)
    assert act.applied[1] == pytest.approx(0.01)
    assert act.applied[0] == pytest.approx(rate * DT * 400)
    for _ in range(600):
        act.command(target)
    assert np.array_equal(act.applied, target)


def test_actuator_delay_then_rate_limit():
    act = ActuatorResponse()
    rate = np.radians(10.0)
    act.reset(delay_steps=20, max_rate_rad_per_sec=rate, dt=DT)
    target = np.array([0.1, 0.1])
    out = np.array([act.command(target).copy() for _ in range(60)])
    assert np.all(out[:20] == 0)  # 지연 동안 그대로
    assert np.allclose(out[20], rate * DT)  # 그 뒤 변화율로 올라간다


def test_actuator_settled_only_after_delay_and_convergence():
    act = ActuatorResponse()
    act.reset(delay_steps=10, max_rate_rad_per_sec=np.radians(20.0), dt=DT)
    zero, target = np.zeros(2), np.array([0.01, 0.0])
    assert act.settled(zero)
    assert not act.settled(target)
    for _ in range(11):
        act.command(target)
    assert not act.settled(target)  # 아직 목표까지 올라가는 중
    for _ in range(400):
        act.command(target)
    assert act.settled(target)


def plate(**items) -> RandomizationConfig:
    return RandomizationConfig(**items)


def test_core_plate_rate_limits_applied_ctrl():
    cfg = plate(plate_max_rate_deg_per_sec=(15.0, 15.0))
    core = MazeTiltCore(MAZE, randomize=cfg)
    core.reset(np.random.default_rng(0))
    max_ctrl = np.radians(15.0) * core.control_period_sec  # 제어 스텝당 최대 변화
    prev_ctrl = core.data.ctrl[core._act_ids].copy()
    prev_tilt = core.tilt_rad()
    for _ in range(10):  # 목표 10° (한계 15° 안)
        core.step(np.array([1.0, 1.0, -1.0, -1.0]))  # 정책의 최대 행동 (20°/s)
        ctrl = core.data.ctrl[core._act_ids].copy()
        tilt = core.tilt_rad()
        assert np.all(np.abs(ctrl - prev_ctrl) <= max_ctrl + 1e-9)
        # 측정한 판 기울기도 그 변화율 안이다 (서보 지연 여유 10%)
        assert np.all(np.abs(tilt - prev_tilt) <= max_ctrl * 1.1)
        prev_ctrl, prev_tilt = ctrl, tilt
    # 목표 기울기는 정책이 낸 값 그대로 쌓이고 판만 못 따라간다
    assert np.abs(core.tilt_target_rad).max() > np.abs(prev_ctrl).max()


def test_core_plate_delay_lags_tilt():
    action = np.array([1.0, 1.0, 1.0, 1.0])
    base = MazeTiltCore(MAZE)
    late = MazeTiltCore(MAZE, randomize=plate(plate_delay_sec=(0.1, 0.1)))
    for core in (base, late):
        core.reset(np.random.default_rng(0))
    start = {id(c): c.tilt_rad() for c in (base, late)}
    moved = {id(c): [] for c in (base, late)}
    for _ in range(6):
        for core in (base, late):
            core.step(action)
            moved[id(core)].append(np.abs(core.tilt_rad() - start[id(core)]).max())
    # 100 ms(2제어 스텝) 늦게 움직이기 시작한다
    assert moved[id(base)][0] > 1e-3
    assert moved[id(late)][0] < 1e-4  # 처짐(수평 오차)만
    assert moved[id(late)][1] < 1e-4
    assert moved[id(late)][3] > 1e-3


def test_fast_path_matches_every_substep():
    """판 응답이 더 변하지 않을 때 한 번에 진행해도 물리 스텝마다 계산한 것과 같다."""
    cfg = plate(plate_delay_sec=(0.02, 0.02), plate_max_rate_deg_per_sec=(18.0, 18.0))
    fast = MazeTiltCore(MAZE, randomize=cfg)
    slow = MazeTiltCore(MAZE, randomize=cfg)
    slow._actuator.fast_path = False
    rng = np.random.default_rng(0)
    ra, rb = np.random.default_rng(5), np.random.default_rng(5)
    fast.reset(ra)
    slow.reset(rb)
    act = np.random.default_rng(1)
    for i in range(80):
        a = act.uniform(-1, 1, size=4) if i < 30 else np.zeros(4)
        x, y = fast.step(a), slow.step(a)
        assert np.array_equal(x.obs, y.obs)
    del rng


def test_plate_values_sampled_in_range():
    cfg = plate(plate_delay_sec=(0.0, 0.1), plate_max_rate_deg_per_sec=(15.0, 20.0))
    core = MazeTiltCore(MAZE, randomize=cfg)
    rng = np.random.default_rng(0)
    for _ in range(40):
        p = core.reset(rng)[1][InfoKeys.RANDOMIZATION]
        assert 0.0 <= p["plate_delay_sec"] <= 0.1
        assert 15.0 <= p["plate_max_rate_deg_per_sec"] <= 20.0


def test_plate_off_by_null_keeps_zero_delay_and_no_limit():
    core = MazeTiltCore(MAZE, randomize=plate(ball_mass_scale=(1.0, 1.0)))
    p = core.reset(np.random.default_rng(0))[1][InfoKeys.RANDOMIZATION]
    assert p["plate_delay_sec"] == 0.0
    assert p["plate_max_rate_deg_per_sec"] is None


def test_other_items_do_not_change_when_plate_toggled():
    """판 응답 항목을 끄고 켜도 다른 항목의 값은 같다 (꺼진 항목도 뽑아서 버린다)."""
    full = load_randomize_config()
    no_plate = RandomizationConfig(
        **{**full.__dict__, "plate_delay_sec": None, "plate_max_rate_deg_per_sec": None}
    )
    a = drive(MazeTiltCore(MAZE, randomize=full), 9, 4, 3)
    b = drive(MazeTiltCore(MAZE, randomize=no_plate), 9, 4, 3)
    for x, y in zip(a, b, strict=True):
        px, py = (
            x["reset"][1][InfoKeys.RANDOMIZATION],
            y["reset"][1][InfoKeys.RANDOMIZATION],
        )
        for key in (
            "ball_mass_scale",
            "friction_slide_scale",
            "friction_roll_scale",
            "obs_delay_steps",
        ):
            assert px[key] == py[key]


def test_plate_zero_delay_without_limit_matches_off():
    """지연 0·속도 제한 없음이면 판 응답을 거쳐도 꺼진 환경과 관측·보상이 같다."""
    off = drive(MazeTiltCore(MAZE), 6, 2, 80)
    cfg = plate(plate_delay_sec=(0.0, 0.0))
    on = drive(MazeTiltCore(MAZE, randomize=cfg), 6, 2, 80)
    for a, b in zip(off, on, strict=True):
        for x, y in zip(a["steps"], b["steps"], strict=True):
            assert np.array_equal(x.obs, y.obs)
            assert x.reward.total == y.reward.total
