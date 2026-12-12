# 트러블슈팅 기록 (postwo)

형식은 [`CONVENTIONS.md`](../../CONVENTIONS.md) 10.2절을 따른다.

| ID | 제목 | 심각도 | 상태 |
|---|---|---|---|
| TS-SIM-01 | 벽 없는 판에서 `waypoint_dir`이 출구 방향과 최대 37° 어긋남 | MAJOR | RESOLVED |
| TS-SIM-02 | 출구 거리 0을 확인하는 C++ 시험 실패 | MINOR | RESOLVED |
| TS-SIM-03 | `maze_gen`의 대각선 규칙이 명세와 다름 | MINOR | OPEN |
| TS-BUILD-01 | ROS를 source한 셸에서 pytest가 `lark` 오류로 실패 | MINOR | WORKAROUND |

---

## TS-SIM-01: `waypoint_dir`이 출구 방향과 어긋남

- 날짜: 2026.12.12
- 심각도 / 상태: MAJOR / RESOLVED (`fix/cce-waypoint-direction`, PR #12로 `dev` 병합 완료)
- 증상: `curriculum_1_empty`에서 출구로부터 30mm 넘게 떨어진 칸의 방향이 직선 방향과 중앙값 11.8°, 최대 37.1° 달랐다. 10°를 넘는 칸이 56%였다.
- 원인 (확인됨): 8방향 격자에는 길이가 같은 최단 경로가 여럿인데, 거리가 가장 작은 이웃을 골라 대각선부터 가는 경로를 따라갔다. 그 경로 위의 50mm 앞 점을 향해 방향이 틀어졌다.
- 놓친 이유: 빈 판 시험이 `path_dist`만 비교하고 방향은 비교하지 않았다.
- 해결: 최단 경로가 여럿이면 출구로 그은 직선에 가장 가까운 칸을 고른다 (`core/src/sim/distance_map.cpp`, `NextCell`).
- 해결 판단 근거:
  - 빈 판 방향 차이 최대 37.1° → 0.6°
  - 미로 6개에서 뽑은 `path_dist`·`d_max` 값은 전과 동일
  - 실제 미로에서 5mm 안에 장애물 영역에 닿는 화살표 2개 → 1개 (788개 중)
  - 회귀 시험 추가: `DistanceMap.EmptyBoardDirectionMatchesStraightLine`, `test_empty_maze_direction_matches_straight_query`
- 영향: `waypoint_dir` 관측 값이 바뀐다. 아직 거리맵을 쓰는 학습 환경이 없어 `ENV_VERSION`은 올리지 않았다.

## TS-SIM-02: 출구 거리 0 시험 실패

- 날짜: 2026.12.12
- 심각도 / 상태: MINOR / RESOLVED
- 증상: `DistanceMap.ZeroAtExitAndPointsToExitNearby`에서 `path_dist_m`이 0이 아니라 `1.8e-17`이었다.
- 원인 (확인됨): 쌍선형 보간의 부동소수점 오차. 시험이 0과 정확히 같은지 비교했다.
- 해결: 허용 오차 `1e-12`로 비교한다.
- 해결 판단 근거: 해당 시험을 포함한 C++ 시험 전체 통과.

## TS-SIM-03: `maze_gen`의 대각선 규칙이 명세와 다름

- 날짜: 2026.12.12
- 심각도 / 상태: MINOR / OPEN
- 증상: `twintilt/sim/maze_gen.py`의 `_PathField`는 양옆 두 칸이 모두 비어야 대각선 이동을 허용한다. `obs_spec.md` 3.2.1절과 C++ 거리맵은 두 칸이 모두 장애물일 때만 막는다.
- 원인: 미확인 (의도한 차이인지 확인 필요)
- 영향: 실제 미로에서 `_PathField`(1mm)와 C++ 거리 차이는 -2.3 ~ +0.4mm였다. 격자와 벽 여유도 달라 이 차이 전부가 대각선 규칙 때문은 아니다.
- 다음 조치: 팀원 A와 맞출지 정한다.

## TS-BUILD-01: pytest `No module named 'lark'`

- 날짜: 2026.12.12
- 심각도 / 상태: MINOR / WORKAROUND
- 증상: `python -m pytest -q tests`가 시험을 시작하기 전에 `ModuleNotFoundError: No module named 'lark'`로 실패했다.
- 원인 (확인됨): ROS 2를 source하면 `PYTHONPATH`에 `/opt/ros/humble`이 들어가고, ROS의 pytest 플러그인이 함께 불려 온다. venv에는 `lark`가 없다.
- 우회: `unset PYTHONPATH` 후 실행한다.
- 판단 근거: `PYTHONPATH`를 비우고 실행하면 시험이 모두 통과한다.
