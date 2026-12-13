"""보여 줄 체크포인트 고르기 (twintilt/rl/mappo/playback.py)."""

from __future__ import annotations

import pytest

from twintilt.rl.mappo.playback import find_checkpoint


def _run(runs, name, stage):
    checkpoints = runs / "mappo" / "env-v1" / name / "checkpoints"
    checkpoints.mkdir(parents=True)
    (checkpoints.parent / "config.yaml").write_text(f"stage: {stage}\n")
    (checkpoints / "best.pt").write_bytes(b"")
    return checkpoints / "best.pt"


def test_prefers_highest_stage(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_checkpoint(tmp_path)
    wanted = _run(tmp_path, "old-stage3_s0", 3)
    _run(tmp_path, "new-stage1_s0", 1)
    assert find_checkpoint(tmp_path) == wanted
