#!/usr/bin/env python3
"""학습 실행 히스토리 엑셀(docs/experiments/run_history.xlsx)을 runs/에서 다시 만든다.

학습이 끝날 때마다 실행하면 새 실행이 한 행씩 쌓인다. PPO·MAPPO 모두 읽는다.
- best 체크포인트를 100회 결정적 평가해 final_eval.json에 저장한다 (이미 있으면 다시 하지 않는다)
- 엑셀의 '메모' 칸에 적은 내용은 다시 만들어도 남는다
- 이 PC의 runs/에 없는 실행(다른 PC에서 학습한 것)의 행과 평가 곡선은 지우지 않고 그대로 옮긴다

예: python scripts/update_run_history.py
    python scripts/update_run_history.py --no-eval      # 평가 없이 기록만
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from twintilt.rl.history import (
    FinalEval,
    Run,
    find_runs,
    load_final_eval,
    load_scalars,
    run_final_eval,
    summarize,
)
from twintilt.rl.logger import Tags
from twintilt.sim.maze_model import REPO_ROOT

DEFAULT_OUT = REPO_ROOT / "docs" / "experiments" / "run_history.xlsx"
RUNS_SHEET = "실행 기록"
SUMMARY_SHEET = "요약"
CURVE_SHEET = "평가 곡선"
GUIDE_SHEET = "안내"
MEMO = "메모"

FONT = "Arial"
HEADER_FILL = PatternFill("solid", fgColor="1F3864")
INPUT_FILL = PatternFill("solid", fgColor="FFFF00")
PCT, INT, DEC2, DATE = "0.0%", "#,##0", "0.00", "yyyy-mm-dd hh:mm"


@dataclass
class Column:
    header: str
    width: int
    fmt: str | None
    value: Callable[[dict[str, Any]], Any]
    note: str = ""


def _get(*keys: str) -> Callable[[dict[str, Any]], Any]:
    def read(row: dict[str, Any]) -> Any:
        value: Any = row
        for key in keys:
            if not isinstance(value, dict) or key not in value:
                return None
            value = value[key]
        return value

    return read


def _fe(name: str) -> Callable[[dict[str, Any]], Any]:
    return lambda row: None if row["final"] is None else getattr(row["final"], name)


def _hidden(row: dict[str, Any]) -> Any:
    sizes = row["run"].algo_config.get("hidden_sizes")
    return None if sizes is None else "×".join(str(s) for s in sizes)


COLUMNS = [
    Column(
        "실행 ID", 30, None, lambda r: r["run"].run_id, "runs/ 아래 경로. 행을 찾는 키"
    ),
    Column("시작 시각", 16, DATE, _get("summary", "start_time")),
    Column("알고리즘", 9, None, lambda r: r["run"].algo),
    Column("실험 ID", 14, None, lambda r: r["run"].exp_id),
    Column("시드", 6, None, lambda r: r["run"].seed),
    Column(
        "단계",
        6,
        None,
        lambda r: r["run"].stage,
        "커리큘럼 단계 1 빈 판, 2 L자, 3 실제 미로, 4 무작위",
    ),
    Column(
        "ENV_VERSION",
        8,
        None,
        lambda r: r["run"].env_version,
        "버전이 다르면 서로 비교하지 않는다 (CONVENTIONS 7.4)",
    ),
    Column(
        "랜덤화",
        7,
        None,
        lambda r: "켬" if r["run"].randomized else "끔",
        "도메인 랜덤화로 학습했는지. ENV_VERSION과 같이 묶어 비교한다 (CONVENTIONS 7.4)",
    ),
    Column(
        "git 커밋",
        11,
        None,
        lambda r: r["run"].git_rev,
        "-dirty: 커밋하지 않은 변경이 있던 상태",
    ),
    Column("이어서 학습", 8, None, lambda r: r["run"].resumes, "--resume 횟수"),
    Column("학습 스텝", 11, INT, _get("summary", "steps"), "기록된 마지막 환경 스텝"),
    Column(
        "학습 시간 [분]",
        9,
        "0.0",
        _get("summary", "minutes"),
        "이어서 학습한 실행은 비움",
    ),
    Column("속도 [step/s]", 9, INT, None, "학습 스텝 ÷ 학습 시간 (수식)"),
    Column("에피소드 수", 9, INT, _get("summary", "episodes")),
    Column(
        "학습 성공률 50% 도달 스텝",
        11,
        INT,
        lambda r: r["summary"]["reach"][0.5],
        "최근 100 에피소드 성공률이 처음 넘은 스텝. 비면 못 넘음",
    ),
    Column("90% 도달 스텝", 10, INT, lambda r: r["summary"]["reach"][0.9]),
    Column("99% 도달 스텝", 10, INT, lambda r: r["summary"]["reach"][0.99]),
    Column("마지막 학습 성공률", 9, PCT, _get("summary", "last_train_success")),
    Column(
        "학습 중 최고 평가 성공률",
        9,
        PCT,
        _get("summary", "best_eval_success"),
        "eval_every_steps마다 eval_episodes회",
    ),
    Column("마지막 평가 성공률", 9, PCT, _get("summary", "last_eval_success")),
    Column("마지막 평가 도달 시간 [s]", 9, DEC2, _get("summary", "last_eval_time")),
    Column(
        "최종 평가 횟수",
        8,
        None,
        _fe("episodes"),
        "best 체크포인트의 결정적 평가. 학습에 안 쓴 시드",
    ),
    Column("최종 성공률", 9, PCT, _fe("success_rate")),
    Column("최종 도달 시간 [s]", 9, DEC2, _fe("mean_time_sec"), "성공한 에피소드 평균"),
    Column("최종 총보상", 9, "0.0", _fe("mean_reward")),
    Column(
        "최종 기울기 변화 [°/step]",
        10,
        DEC2,
        _fe("tilt_change_mean_deg"),
        "스텝당 |Δθ| 평균. 한계는 √2 ≈ 1.41°",
    ),
    Column("총 스텝 설정", 11, INT, lambda r: r["run"].algo_config.get("total_steps")),
    Column("학습률", 8, "0.0E+00", lambda r: r["run"].algo_config.get("lr")),
    Column("병렬 환경", 7, None, lambda r: r["run"].algo_config.get("n_envs")),
    Column("n_steps", 7, None, lambda r: r["run"].algo_config.get("n_steps")),
    Column("에폭", 6, None, lambda r: r["run"].algo_config.get("epochs")),
    Column(
        "미니배치 수", 7, None, lambda r: r["run"].algo_config.get("num_minibatches")
    ),
    Column("엔트로피 계수", 8, None, lambda r: r["run"].algo_config.get("ent_coef")),
    Column("네트워크", 8, None, _hidden),
    Column(
        "MAPPO critic 입력", 9, None, lambda r: r["run"].algo_config.get("critic_input")
    ),
    Column(
        "MAPPO actor 공유", 8, None, lambda r: r["run"].algo_config.get("share_actor")
    ),
    Column(
        "보상 k (진행)", 8, None, _get("run_config", "reward", "progress_coef_per_m")
    ),
    Column("보상 λ (부드러움)", 9, None, _get("run_config", "reward", "smooth_coef")),
    Column("시간 감점", 7, None, _get("run_config", "reward", "time_penalty")),
    Column("성공 보상", 7, None, _get("run_config", "reward", "success_reward")),
    Column("시간 초과 감점", 8, None, _get("run_config", "reward", "timeout_penalty")),
    Column(
        MEMO,
        40,
        None,
        lambda r: r["memo"],
        "직접 적는 칸 (노란색). 다시 만들어도 남는다",
    ),
]
COL = {c.header: get_column_letter(i + 1) for i, c in enumerate(COLUMNS)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", default=REPO_ROOT / "runs", type=Path)
    parser.add_argument("--out", default=DEFAULT_OUT, type=Path)
    parser.add_argument("--eval-episodes", type=int, default=100, help="README: 100회")
    parser.add_argument(
        "--eval-seed", type=int, default=20000, help="학습 중 평가(10000)와 다른 시드"
    )
    parser.add_argument(
        "--no-eval", action="store_true", help="새 최종 평가를 하지 않는다"
    )
    return parser.parse_args()


def read_previous(path: Path) -> tuple[dict[str, dict], dict[str, list[tuple]]]:
    """기존 엑셀의 (실행 ID → 열 이름별 값, 실행 ID → 평가 곡선 행들)."""
    if not path.exists():
        return {}, {}
    book = load_workbook(path)
    values = book[RUNS_SHEET].iter_rows(values_only=True)
    header = next(values)
    records = (dict(zip(header, row)) for row in values)
    rows = {r["실행 ID"]: r for r in records if r.get("실행 ID")}
    for row in rows.values():
        # 랜덤화 열이 생기기 전에 쓴 행은 끈 실행이다
        row["랜덤화"] = row.get("랜덤화") or "끔"
    curves: dict[str, list[tuple]] = {}
    for row in book[CURVE_SHEET].iter_rows(min_row=2, values_only=True):
        if row[0]:
            curves.setdefault(row[0], []).append(tuple(row))
    return rows, curves


def cells_for(row: dict[str, Any]) -> dict[str, Any]:
    """실행 하나의 열 이름별 값. 수식 열(속도)은 쓸 때 만든다."""
    return {c.header: c.value(row) for c in COLUMNS if c.header != "속도 [step/s]"}


def curve_for(row: dict[str, Any]) -> list[tuple]:
    run_id = row["run"].run_id
    times = {int(s): v for s, v in row["scalars"].get(Tags.EVAL_MEAN_TIME_SEC)}
    return [
        (run_id, int(step), float(success), times.get(int(step)))
        for step, success in row["scalars"].get(Tags.EVAL_SUCCESS_RATE)
    ]


def sort_key(cells: dict[str, Any]) -> tuple:
    return (
        cells["알고리즘"],
        cells["ENV_VERSION"],
        cells["랜덤화"],
        cells["실험 ID"],
        cells["시드"],
    )


def final_eval_for(run: Run, args: argparse.Namespace) -> FinalEval | None:
    cached = load_final_eval(run)
    fresh = (
        cached
        and cached.episodes == args.eval_episodes
        and cached.seed == args.eval_seed
    )
    if fresh or args.no_eval:
        return cached
    print(f"  최종 평가 {args.eval_episodes}회: {run.run_id}", flush=True)
    return run_final_eval(run, args.eval_episodes, args.eval_seed)


def style_header(sheet, widths: list[int]) -> None:
    for i, width in enumerate(widths, start=1):
        cell = sheet.cell(row=1, column=i)
        cell.font = Font(name=FONT, bold=True, color="FFFFFF")
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(
            wrap_text=True, vertical="center", horizontal="center"
        )
        sheet.column_dimensions[get_column_letter(i)].width = width
    sheet.row_dimensions[1].height = 45
    sheet.freeze_panes = "B2"


def write_runs(wb: Workbook, rows: list[dict[str, Any]]) -> None:
    sheet = wb.create_sheet(RUNS_SHEET)
    for col, column in enumerate(COLUMNS, start=1):
        cell = sheet.cell(row=1, column=col, value=column.header)
        if column.note:
            cell.comment = Comment(column.note, "update_run_history")
    for r, row in enumerate(rows, start=2):
        for col, column in enumerate(COLUMNS, start=1):
            if column.header == "속도 [step/s]":
                s, m = f"{COL['학습 스텝']}{r}", f"{COL['학습 시간 [분]']}{r}"
                value = f'=IF(AND(ISNUMBER({s}),ISNUMBER({m}),{m}>0),{s}/({m}*60),"")'
            else:
                value = row.get(column.header)
            cell = sheet.cell(row=r, column=col, value=value)
            cell.font = Font(name=FONT)
            if column.fmt:
                cell.number_format = column.fmt
            if column.header == MEMO:
                cell.fill = INPUT_FILL
                cell.alignment = Alignment(wrap_text=True, vertical="top")
    style_header(sheet, [c.width for c in COLUMNS])
    sheet.auto_filter.ref = (
        f"A1:{get_column_letter(len(COLUMNS))}{max(len(rows) + 1, 2)}"
    )


def write_summary(wb: Workbook, rows: list[dict[str, Any]]) -> None:
    """같은 (알고리즘, 실험 ID, 단계, ENV_VERSION, 랜덤화)의 시드들을 수식으로 모은다."""
    sheet = wb.create_sheet(SUMMARY_SHEET)
    headers = [
        ("알고리즘", 9, None),
        ("실험 ID", 14, None),
        ("단계", 6, None),
        ("ENV_VERSION", 8, None),
        ("랜덤화", 7, None),
        ("시드 수", 7, None),
        ("최종 평가된 시드 수", 9, None),
        ("평균 최종 성공률", 10, PCT),
        ("최소 최종 성공률", 10, PCT),
        ("최종 성공률 표준편차", 10, PCT),
        ("평균 최종 도달 시간 [s]", 10, DEC2),
        ("도달 시간 표준편차 [s]", 10, DEC2),
        ("평균 99% 도달 스텝", 11, INT),
        ("평균 학습 시간 [분]", 9, "0.0"),
    ]
    for col, (header, _, _) in enumerate(headers, start=1):
        sheet.cell(row=1, column=col, value=header)
    last = max(len(rows) + 1, 2)

    def rng(header: str) -> str:
        c = COL[header]
        return f"'{RUNS_SHEET}'!${c}$2:${c}${last}"

    groups = sorted(
        {
            (r["알고리즘"], r["실험 ID"], r["단계"], r["ENV_VERSION"], r["랜덤화"])
            for r in rows
        },
        key=lambda g: (g[3], g[4], g[2] or 0, g[0], g[1]),
    )
    keys = ("알고리즘", "실험 ID", "단계", "ENV_VERSION", "랜덤화")
    for r, group in enumerate(groups, start=2):
        for col, value in enumerate(group, start=1):
            sheet.cell(row=r, column=col, value=value)
        crit = ",".join(
            f"{rng(k)},$" + f"{get_column_letter(i + 1)}{r}" for i, k in enumerate(keys)
        )
        mask = "*".join(
            f"({rng(k)}=${get_column_letter(i + 1)}{r})" for i, k in enumerate(keys)
        )

        def std(header: str, mean_cell: str, mask: str = mask, crit: str = crit) -> str:
            x = rng(header)
            return (
                f'=IFERROR(SQRT(SUMPRODUCT({mask}*({x}<>"")*({x}-{mean_cell})^2)'
                f'/(COUNTIFS({crit},{x},"<>")-1)),"")'
            )

        formulas = [
            f"=COUNTIFS({crit})",
            f'=COUNTIFS({crit},{rng("최종 성공률")},"<>")',
            f'=IFERROR(AVERAGEIFS({rng("최종 성공률")},{crit}),"")',
            f'=IF(G{r}>0,_xlfn.MINIFS({rng("최종 성공률")},{crit}),"")',
            std("최종 성공률", f"H{r}"),
            f'=IFERROR(AVERAGEIFS({rng("최종 도달 시간 [s]")},{crit}),"")',
            std("최종 도달 시간 [s]", f"K{r}"),
            f'=IFERROR(AVERAGEIFS({rng("99% 도달 스텝")},{crit}),"")',
            f'=IFERROR(AVERAGEIFS({rng("학습 시간 [분]")},{crit}),"")',
        ]
        for col, formula in enumerate(formulas, start=len(keys) + 1):
            sheet.cell(row=r, column=col, value=formula)
        for col, (_, _, fmt) in enumerate(headers, start=1):
            cell = sheet.cell(row=r, column=col)
            cell.font = Font(name=FONT)
            if fmt:
                cell.number_format = fmt
    style_header(sheet, [w for _, w, _ in headers])
    sheet.freeze_panes = "A2"
    note_row = len(groups) + 3
    sheet.cell(
        row=note_row,
        column=1,
        value="표준편차는 표본 표준편차(n-1), 시드가 1개면 비움. 99% 도달 스텝은 도달한 시드만 평균.",
    ).font = Font(name=FONT, italic=True, color="666666")


def write_curves(wb: Workbook, curves: list[tuple]) -> None:
    sheet = wb.create_sheet(CURVE_SHEET)
    headers = [
        ("실행 ID", 30, None),
        ("환경 스텝", 11, INT),
        ("평가 성공률", 10, PCT),
        ("평가 도달 시간 [s]", 10, DEC2),
    ]
    for col, (header, _, _) in enumerate(headers, start=1):
        sheet.cell(row=1, column=col, value=header)
    for r, values in enumerate(curves, start=2):
        for col, value in enumerate(values, start=1):
            cell = sheet.cell(row=r, column=col, value=value)
            cell.font = Font(name=FONT)
            if headers[col - 1][2]:
                cell.number_format = headers[col - 1][2]
    style_header(sheet, [w for _, w, _ in headers])
    sheet.auto_filter.ref = f"A1:D{max(len(curves) + 1, 2)}"


def write_guide(wb: Workbook, out: Path) -> None:
    sheet = wb.create_sheet(GUIDE_SHEET, 0)
    lines = [
        ("학습 실행 히스토리", True),
        ("", False),
        ("갱신 방법 (학습이 끝날 때마다)", True),
        (
            "cd TwinTilt && env -u PYTHONPATH .venv/bin/python scripts/update_run_history.py",
            False,
        ),
        (
            "runs/ 아래의 모든 실행(PPO·MAPPO)을 읽어 이 파일을 다시 만든다. 새 실행은 best 체크포인트를 100회 평가한다(실행마다 약 10~20초).",
            False,
        ),
        (
            "runs/는 PC마다 따로라서, 다른 사람의 실행은 그 사람이 갱신해 커밋해야 이 파일에 들어온다. 이 PC에 없는 실행의 행은 지우지 않는다.",
            False,
        ),
        ("", False),
        ("시트", True),
        (
            f"{RUNS_SHEET}: 실행 하나가 한 행. 학습 기록 요약, 최종 평가, 하이퍼파라미터, 보상 계수. 열 이름에 마우스를 올리면 설명이 나온다.",
            False,
        ),
        (
            f"{SUMMARY_SHEET}: 같은 알고리즘·실험 ID·단계·ENV_VERSION·랜덤화의 시드들을 평균 낸 표 (수식). 평가 지표 규칙은 시드 3개 × 100회.",
            False,
        ),
        (
            f"{CURVE_SHEET}: 학습 중 평가(10만 스텝마다 20회)의 성공률·도달 시간. 필터로 실행을 골라 그래프를 그릴 수 있다.",
            False,
        ),
        ("", False),
        ("직접 적는 칸", True),
        (
            f"{RUNS_SHEET}의 '{MEMO}' 열(노란색)만 직접 적는다. 무엇을 바꿨는지, 결과 해석 등. 다시 만들어도 실행 ID로 찾아 그대로 남는다.",
            False,
        ),
        (
            "나머지 칸은 스크립트가 덮어쓰므로 고치지 않는다. 값이 틀리면 runs/ 기록이나 스크립트를 고친다.",
            False,
        ),
        ("", False),
        ("지표 정의", True),
        (
            "성공률: 공이 출구 반경(21 mm) 안에 들어간 에피소드 비율. 강화학습의 '정확도'에 해당한다.",
            False,
        ),
        (
            "학습 성공률: 학습 중 최근 100 에피소드 (탐색 잡음 있음). 평가 성공률: 잡음 없는 결정적 행동.",
            False,
        ),
        (
            "최종 평가: best 체크포인트를 학습 중 평가(시드 10000)와 다른 시드 20000으로 100회. README 평가 지표와 같다.",
            False,
        ),
        (
            "학습률은 학습 내내 고정된 하이퍼파라미터라 곡선이 아닌 값으로 적는다.",
            False,
        ),
        ("", False),
        ("그래프", True),
        (
            "env -u PYTHONPATH .venv/bin/python scripts/plot_runs.py --exp-id ppo-stage3 --out <폴더>",
            False,
        ),
    ]
    for r, (text, bold) in enumerate(lines, start=1):
        cell = sheet.cell(row=r, column=1, value=text)
        cell.font = Font(name=FONT, bold=bold, size=13 if r == 1 else 10)
    sheet.column_dimensions["A"].width = 130


def main() -> None:
    args = parse_args()
    previous, previous_curves = read_previous(args.out)
    rows, curves = {}, {}
    for run in find_runs(args.runs):
        scalars = load_scalars(run.path)
        row = {
            "run": run,
            "run_config": run.config,
            "scalars": scalars,
            "summary": summarize(run, scalars),
            "final": final_eval_for(run, args),
            "memo": previous.get(run.run_id, {}).get(MEMO),
        }
        rows[run.run_id] = cells_for(row)
        curves[run.run_id] = curve_for(row)
    local = len(rows)
    for run_id, cells in previous.items():  # 이 PC에 없는 실행은 그대로 옮긴다
        if run_id not in rows:
            rows[run_id] = cells
            curves[run_id] = previous_curves.get(run_id, [])
    ordered = sorted(rows.values(), key=sort_key)
    wb = Workbook()
    wb.remove(wb.active)
    write_guide(wb, args.out)
    write_runs(wb, ordered)
    write_summary(wb, ordered)
    write_curves(wb, [point for r in ordered for point in curves[r["실행 ID"]]])
    # openpyxl은 수식 결과를 저장하지 않으므로 열 때 다시 계산하게 한다
    wb.calculation.fullCalcOnLoad = True
    args.out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(args.out)
    print(
        f"{len(ordered)}개 실행 (이 PC {local}, 기존 {len(ordered) - local}) → {args.out}"
    )


if __name__ == "__main__":
    main()
