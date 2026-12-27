"""대시보드의 정책 시작·정지 (scripts/mujoco_bridge.py의 PolicySource)."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest

from twintilt.envs.env_single import MazeTiltSingleEnv
from twintilt.sim.maze_gen import curriculum_maze
from twintilt.sim.maze_model import REPO_ROOT

_spec = importlib.util.spec_from_file_location(
    "mujoco_bridge", REPO_ROOT / "scripts" / "mujoco_bridge.py"
)
bridge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bridge)


class FakePolicy(SimpleNamespace):
    """판을 한쪽으로만 기울이는 정책."""

    def __init__(self, run):
        maze = curriculum_maze(3)
        env = MazeTiltSingleEnv(maze)
        super().__init__(run=run, maze=maze, env=env, stage=3, action_scale=0.45)
        self.period = env.core.control_period_sec
        self.restart()

    def restart(self):
        self.episodes = self.successes = 0
        self.last_episode_sec = None
        self.env.reset(seed=0)

    def step(self):
        self.env.step(np.full(4, 0.3))


def test_waits_for_start_and_freezes_on_stop():
    source = bridge.PolicySource(
        {"ppo": FakePolicy("ppo_s1"), "mappo": FakePolicy("mappo_s0")}
    )
    for _ in range(3):
        state = source.step()
    assert (state["t"], state["pitch"], state["roll"]) == (0.0, 0.0, 0.0)
    assert state["play"]["algo"] is None and not state["play"]["running"]

    source.control({"start": ["mappo"]})
    for _ in range(3):
        state = source.step()
    assert state["run"] == "mappo_s0" and state["play"]["running"]
    assert state["t"] == pytest.approx(0.15)
    assert state["episodeTime"] == pytest.approx(0.15)

    source.control({"stop": ["1"]})
    stopped = source.step()
    assert not stopped["play"]["running"]
    assert source.step() == stopped

    source.control({"start": ["ppo"]})
    state = source.step()
    assert (state["run"], state["t"]) == ("ppo_s1", pytest.approx(0.05))


def test_missing_policy_cannot_start():
    source = bridge.PolicySource({"ppo": FakePolicy("a")}, {"mappo": "파일 없음"})
    assert source.step()["play"]["policies"]["mappo"] == {"error": "파일 없음"}
    with pytest.raises(KeyError):
        source.control({"start": ["mappo"]})
    with pytest.raises(ValueError, match="모르는 조작"):
        source.control({})
    assert not source.running


def test_runs_without_any_policy():
    source = bridge.PolicySource({}, {"ppo": "없음", "mappo": "없음"})
    assert source.step()["run"] == ""
