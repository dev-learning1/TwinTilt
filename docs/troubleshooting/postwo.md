# 트러블슈팅 기록 (postwo)

형식은 [`CONVENTIONS.md`](../../CONVENTIONS.md) 10.2절을 따른다.

| ID | 제목 | 심각도 | 상태 |
|---|---|---|---|
| TS-SIM-01 | 벽 없는 판에서 `waypoint_dir`이 출구 방향과 최대 37° 어긋남 | MAJOR | RESOLVED |
| TS-SIM-02 | 출구 거리 0을 확인하는 C++ 시험 실패 | MINOR | RESOLVED |
| TS-SIM-03 | `maze_gen`의 대각선 규칙이 명세와 다름 | MINOR | OPEN |
| TS-SIM-04 | FR5 두 팔 모델에서 충돌 없는 IK 해가 하나도 없음 | MAJOR | RESOLVED |
| TS-RL-01 | 학습 기록 읽기를 합친 뒤 곡선 값이 달라짐 | MINOR | RESOLVED |
| TS-INFRA-01 | MuJoCo 브리지를 다시 띄우면 열린 화면의 영상이 멈춤 | MINOR | RESOLVED |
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

## TS-SIM-04: FR5 두 팔 IK 해가 모두 충돌로 버려짐

- 날짜: 2026.12.13
- 심각도 / 상태: MAJOR / RESOLVED (PR #17로 `dev` 병합 완료)
- 증상: 두 팔의 배치를 고르는 탐색에서 "IK가 풀리고 충돌이 없는 자세"가 하나도 나오지 않았다.
- 원인 (확인됨): IK는 풀렸지만 모든 해에서 접촉이 있었다. 해 10개를 모아 접촉 쌍을 세니 `base_link`–`j1_Link` 40건, `gripper`–`j3_Link` 20건뿐이었다. 메시가 서로 겹치는 부품 쌍이다.
- 해결: `assets/mjcf/fr5_pgea.xml`에서 두 쌍을 접촉에서 제외한다 (ToyFactory `scene.xml`과 같음).
- 해결 판단 근거:
  - 탐색이 배치를 찾았다
  - `tests/test_fr5_dual.py`: 시작 자세의 접촉 0개, 기울기 ±15° 9개 자세에서 접촉 0개, 판 기울기 오차 0.3° 미만

## TS-RL-01: 학습 곡선 값이 달라짐

- 날짜: 2026.12.13
- 심각도 / 상태: MINOR / RESOLVED (`17cb722`, PR #20으로 `dev` 병합 완료)
- 증상: 대시보드의 학습 기록 읽기를 `twintilt/rl/history.py`로 바꾸자, 실행 23건 중 22건의 곡선 값이 전과 달랐다. `G1-ref-stage2_s0`의 평균 에피소드 길이는 1.10s에서 1.15s가 됐다.
- 원인 (확인됨): `load_scalars`가 `(step, 값)`으로 정렬했다. 병렬 환경은 같은 step에 여러 에피소드가 끝나므로, 그 기록들이 값 크기순으로 섞여 "마지막 값"이 그 step의 최댓값이 됐다.
- 해결: step만으로 정렬해 기록 순서를 지킨다.
- 해결 판단 근거:
  - 23건을 다시 비교해 곡선·길이·성공률이 모두 전과 같았다
  - 회귀 시험 추가: `test_same_step_keeps_logged_order`
- 영향: `run_history.xlsx`는 다시 만들지 않았다. 다시 만들면 "마지막 값" 칸이 달라질 수 있다.

## TS-INFRA-01: 브리지를 다시 띄우면 영상이 멈춤

- 날짜: 2026.12.13
- 심각도 / 상태: MINOR / RESOLVED (`0203035`, PR #20으로 `dev` 병합 완료)
- 증상: `scripts/mujoco_bridge.py`를 다시 띄워도 열려 있던 라이브 화면의 영상은 갱신되지 않았다. 색을 바꾼 뒤에도 화면이 "이전과 같다"는 확인 결과가 있었다 (그 화면에서 이것이 원인이었는지는 미확인).
- 원인 (확인됨): 영상(MJPEG)은 `<img>`의 연결 하나로 받는데, 연결이 끊겨도 주소가 같으면 다시 열지 않는다.
- 해결: 브리지가 뜰 때 만든 `instance` 값을 상태에 넣고, 영상 주소에 `?v=<instance>`를 붙여 값이 바뀌면 다시 연결한다.
- 해결 판단 근거: 화면을 연 채 브리지를 종료하니, 새로고침 없이 영상 주소의 `v`가 새 값으로 바뀌고 두 영상(960×720, 480×360)이 다시 나왔다.
