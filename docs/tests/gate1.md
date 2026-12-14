# 관문 1: 벽 없는 판에서 성공

> 2026.12.14 작성. **시뮬레이션 결과다.** `ENV_VERSION 2` (출구 원 진입 순간 속도 0.3 m/s 이하면 성공).
> PPO는 끝났고, MAPPO는 B의 v2 재학습(12.15~16) 뒤 4절에 채운다.

## 1. 기준

| 항목 | 내용 |
|---|---|
| 날짜 | 12.16 (수) |
| 확인 기준 | 커리큘럼 1단계(벽 없는 판)에서 두 방식 모두 목표 도달 ([`COMMIT_RULES.md`](../../COMMIT_RULES.md) 4절) |
| 판정 | 두 방식 모두 시드 3개 × 100회 성공률 90% 이상이면 통과로 본다. 관문 2(90%)와 같은 잣대를 쓴다 |
| 동결 대상 | 관측·행동 형식(`docs/obs_spec.md`), 보상 함수 형태 |
| 통과 후 | `dev` → `main` PR, 태그 `v0.1.0` |

## 2. 조건

| 항목 | 값 |
|---|---|
| 정책 | 커리큘럼 학습(`configs/curriculum.yaml`, 1단계 → … → 4단계)의 best 체크포인트. 1단계만 학습한 정책이 아니다 |
| 학습 | 300만 스텝, 시드 0·1·2 |
| 평가 | `scripts/evaluate.py`, 1단계 미로, 결정적 행동, seed 20000, 100회. PPO와 MAPPO는 같은 출발 위치로 평가된다 |
| 실행 | PPO: `ppo/env-v2/ppo-curriculum_s0~2` (A의 PC, 학습 커밋 8ed53ff, 평가 커밋 9ccf633) |

## 3. PPO 결과

| 시드 | 성공률 | 평균 도달 시간 | 첫 진입에 성공 | 첫 진입 속도 (중앙값) | 기울기 변화 | 1단계 통과 (2단계 승급) 스텝 |
|---|---|---|---|---|---|---|
| 0 | 100% | 1.79 s | 100% | 0.23 m/s | 0.47°/스텝 | 89,216 |
| 1 | 100% | 1.31 s | 94% | 0.27 m/s | 0.77°/스텝 | 307,848 |
| 2 | 100% | 1.40 s | 100% | 0.28 m/s | 0.59°/스텝 | 51,552 |
| 평균 | **100%** | 1.50 s | 98% | 0.26 m/s | 0.61°/스텝 | 149,539 |

- 300회 모두 성공했다. 시간 초과, 판 밖 이탈은 없다
- 성공한 진입 속도의 최댓값은 0.297 m/s로 상한(0.3) 이하다
- 시드 1은 6회가 출구를 0.3 m/s보다 빠르게 지나간 뒤 다시 들어와 성공했다. 1단계 통과도 다른 시드보다 3~6배 늦었다
- 1단계 통과 스텝은 TensorBoard `curriculum/level`이 처음 1이 된 스텝이다

**PPO는 관문 1 기준을 넘었다.**

## 4. MAPPO 결과

B의 v2 재학습 뒤 아래 명령으로 채운다. 표 형식은 3절과 같다.

```bash
python scripts/evaluate.py --exp mappo-curriculum --stages 1 --out docs/tests/data/gate1_mappo.json
```

참고: v1에서는 MAPPO 세 시드 모두 1단계 100회 100%였다 ([`E-01`](../experiments/E-01_curriculum_compare.md) 3절). v2와 함께 비교하지는 않는다.

## 5. 판정

- [x] PPO: 100% (시드 3개 × 100회)
- [ ] MAPPO
- [ ] `docs/obs_spec.md` 상태를 "초안"에서 "확정"으로 바꾸기 (A·B 확인)
- [ ] `dev` → `main` PR, 태그 `v0.1.0`

## 6. 다시 만들기

```bash
python scripts/train_ppo.py --curriculum --seed 0 --exp-id ppo-curriculum --total-steps 3000000   # 시드 0, 1, 2
python scripts/evaluate.py --exp ppo-curriculum --stages 1 --out docs/tests/data/gate1_ppo.json
```

평가 원본(에피소드별 기록 포함): [`data/gate1_ppo.json`](./data/gate1_ppo.json)
