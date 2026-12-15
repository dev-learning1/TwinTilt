"""실행 히스토리 엑셀(scripts/update_run_history.py) 시험."""

import importlib.util
import sys

import pytest

from twintilt.rl.logger import RunLogger, Tags
from twintilt.sim.maze_model import REPO_ROOT

pytest.importorskip("openpyxl")
from openpyxl import load_workbook


def load_script():
    path = REPO_ROOT / "scripts" / "update_run_history.py"
    spec = importlib.util.spec_from_file_location("update_run_history", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclass가 모듈을 찾는다
    spec.loader.exec_module(module)
    return module


def write_run(root, algo, exp_id):
    config = {"algo": algo, "exp_id": exp_id, "seed": 0, "stage": 3, "env_version": 1}
    with RunLogger(algo, exp_id, 0, config, root=root) as logger:
        logger.log_scalar(Tags.TRAIN_SUCCESS_RATE, 1.0, 100)
        logger.log_scalar(Tags.TRAIN_EPISODE_LENGTH, 50.0, 100)
        logger.log_scalar(Tags.EVAL_SUCCESS_RATE, 0.8, 100)


def test_rows_from_another_pc_are_kept(tmp_path, monkeypatch):
    script = load_script()
    out = tmp_path / "history.xlsx"

    def update(runs):
        argv = ["x", "--runs", str(runs), "--out", str(out), "--no-eval"]
        monkeypatch.setattr(sys, "argv", argv)
        script.main()

    write_run(tmp_path / "pc_a", "ppo", "a")
    update(tmp_path / "pc_a")
    book = load_workbook(out)
    memo_col = [c.value for c in book[script.RUNS_SHEET][1]].index(script.MEMO) + 1
    book[script.RUNS_SHEET].cell(row=2, column=memo_col, value="A의 메모")
    book.save(out)

    write_run(tmp_path / "pc_b", "mappo", "b")
    update(tmp_path / "pc_b")
    update(tmp_path / "pc_b")  # 다시 만들어도 늘거나 줄지 않는다

    book = load_workbook(out)
    rows = list(book[script.RUNS_SHEET].iter_rows(values_only=True))
    records = {r[0]: dict(zip(rows[0], r)) for r in rows[1:]}
    assert list(records) == ["mappo/env-v1/b_s0", "ppo/env-v1/a_s0"]
    assert records["ppo/env-v1/a_s0"][script.MEMO] == "A의 메모"
    assert records["ppo/env-v1/a_s0"]["학습 스텝"] == 100
    curves = list(book[script.CURVE_SHEET].iter_rows(min_row=2, values_only=True))
    assert [c[0] for c in curves] == ["mappo/env-v1/b_s0", "ppo/env-v1/a_s0"]
    assert book[script.SUMMARY_SHEET].max_row >= 3


def test_randomize_column_and_summary_groups(tmp_path, monkeypatch):
    """랜덤화 켬/끔은 별도 열이고 요약 표에서도 따로 묶인다. 열이 없던 옛 행은 끔으로 읽는다."""
    from twintilt.envs.randomize import load_randomize_config

    script = load_script()
    out = tmp_path / "history.xlsx"
    runs = tmp_path / "runs"
    write_run(runs, "ppo", "e")
    config = {
        "algo": "ppo",
        "exp_id": "e-dr",
        "seed": 0,
        "stage": 3,
        "env_version": 1,
        "randomize": load_randomize_config().to_dict(),
    }
    with RunLogger("ppo", "e-dr", 0, config, root=runs) as logger:
        logger.log_scalar(Tags.TRAIN_SUCCESS_RATE, 1.0, 100)
        logger.log_scalar(Tags.TRAIN_EPISODE_LENGTH, 50.0, 100)
        logger.log_scalar(Tags.EVAL_SUCCESS_RATE, 0.9, 100)
    monkeypatch.setattr(
        sys, "argv", ["x", "--runs", str(runs), "--out", str(out), "--no-eval"]
    )
    script.main()
    book = load_workbook(out)
    header = [c.value for c in book[script.RUNS_SHEET][1]]
    col = header.index("랜덤화")
    labels = {
        row[header.index("실험 ID")]: row[col]
        for row in book[script.RUNS_SHEET].iter_rows(min_row=2, values_only=True)
    }
    assert labels == {"e": "끔", "e-dr": "켬"}
    summary = [
        row for row in book[script.SUMMARY_SHEET].iter_rows(min_row=2, values_only=True)
    ]
    groups = {(r[1], r[4]) for r in summary if r[1]}
    assert groups == {("e", "끔"), ("e-dr", "켬")}
