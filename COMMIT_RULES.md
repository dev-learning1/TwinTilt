# Commit & Branch Rules

> 이 문서는 TwinTilt 팀(팀원 A·B)이 합의한 Git 작업 규칙이다. 별도의 외부 규정 문서는 없으며, 이 문서 자체가 원본이다. 규칙을 바꾸려면 6절 변경 절차를 따른다.
> 네이밍·리포 구조는 [`CONVENTIONS.md`](./CONVENTIONS.md), 프로젝트 소개와 폴더 구조는 [`README.md`](./README.md)를 본다.

## 1. 브랜치 전략 [확정]

| 브랜치 | 머지 방향 | 용도 |
|---|---|---|
| `main` | ← `dev` | 관문을 통과한 소스만. 관문 지점(4절)에 태그를 붙인다 |
| `dev` | ← `feature/*` 등 | 통합 브랜치이자 리포 기본 브랜치. 평소 작업은 여기로 모인다 |
| `feature/<이름>-<기능>` | → `dev` | 기능 개발 (`feature/cce-distance-map`) |
| `fix/<이름>-<내용>` | → `dev` | 버그 수정 (`fix/cce-bfs-diagonal-step`) |
| `docs/<이름>-<문서명>` | → `dev` | 문서 작업 (`docs/cce-obs-spec`) |
| `chore/<이름>-<내용>` | → `dev` | 빌드·설정·의존성 변경 (`chore/cce-pin-mujoco-version`) |
| `exp/<이름>-<실험ID>` | → `dev` (결과 기록만) | 학습 실험용 설정 변경 (`exp/cce-e05-critic-input`). 실험 코드가 채택되면 `feature/`로 정리해 올린다 |

**절대 규칙: `main`과 `dev`에 직접 커밋·푸시하지 않는다.** 항상 위 접두어 중 하나로 브랜치를 만들고, PR로 `dev`에 머지한 뒤 `dev` → `main` PR로만 `main`에 반영한다.

브랜치명 형식: 소문자 + 숫자 + 하이픈. `<이름>`은 GitHub 아이디. 브랜치명 자체에는 한글을 쓰지 않는다. 두 사람이 함께 작업하는 브랜치는 `<이름>-`을 빼고 `<접두어>/<기능>`으로 쓴다 (`feature/core`, [`CONVENTIONS.md`](./CONVENTIONS.md) 4.1절).

## 2. 커밋 메시지 [확정]

형식:

```
<type>(<scope>): <subject>
```

- `type`, `scope`는 영문으로 쓴다.
- `scope`는 선택이며 아래 목록 중 하나만 쓴다. 리포 구조(디렉토리/모듈)와 1:1로 대응한다.
- 시험·실험 기록 커밋은 `scope`에 ID를 넣는다. 시나리오 시험은 `S-` + 두 자리(예: `S-01`), 단위 시험은 `T-` + 두 자리(예: `T-03`), 학습 실험은 `E-` + 두 자리(예: `E-05`). ([`CONVENTIONS.md`](./CONVENTIONS.md) 10.1절)
- `subject`는 **한글로**, 명령형·서술형으로 간결하게 쓰고 마침표를 붙이지 않는다.
- 환경 버전(`ENV_VERSION`)을 올리는 커밋은 본문에 `ENV_VERSION: 3 → 4`와 바뀐 내용을 적는다. ([`CONVENTIONS.md`](./CONVENTIONS.md) 7.4절)

| type | 설명 | 예시 |
|---|---|---|
| `feat` | 새 기능 추가 | `feat(sim): BFS 거리맵과 다음 경유점 방향 계산 추가` |
| `fix` | 버그 수정 | `fix(env): 시간 초과 시 종료 보상이 두 번 더해지는 문제 수정` |
| `docs` | 문서 변경 | `docs: 협업 컨벤션 문서 추가` |
| `test` | 시험·실험 추가·기록 | `test(E-05): critic 입력별 MAPPO 학습 곡선 기록` |
| `refactor` | 동작 변화 없는 구조 변경 | `refactor(control): 기울기 제한을 safety 모듈로 분리` |
| `chore` | 빌드·설정·의존성 | `chore: 학습 체크포인트와 TensorBoard 로그 git 제외 처리` |

### scope 목록

| scope | 대상 | 기능 번호(계획서) |
|---|---|---|
| `sim` | `assets/mjcf/` (MJCF 모델), `twintilt/sim/` (미로 생성기), `core/src/sim/` (거리맵) | 1~4 |
| `env` | `twintilt/envs/` (Gymnasium·PettingZoo 래퍼, 보상, 도메인 랜덤화), `core/src/obs/` (관측 계산) | 5~7, 11 |
| `rl` | `twintilt/rl/` 공통 (커리큘럼 스케줄러, 학습 기록) | 10, 12 |
| `ppo` | 단일 정책 학습 (`scripts/train_ppo.py`, `configs/ppo*.yaml`) | 8 |
| `mappo` | MAPPO 구현·학습 (`twintilt/rl/mappo/`, `scripts/train_mappo.py`, `configs/mappo*.yaml`) | 9 |
| `vision` | `core/src/vision/` (카메라 보정, 공 추적), `core/apps/calib` | 13, 14 |
| `control` | `core/src/control/` (IK 제어기, 안전 기능), `ros/` (FR5 ROS 2 드라이버 patch·launch) | 15~17 |
| `real` | 실제 로봇 통합 (`core/apps/run_real.cpp`, `scripts/export_onnx.py`, `configs/real.yaml`) | 18 |
| `eval` | 평가·분석 (`scripts/evaluate.py`, `analysis/`) | 19, 20 |
| `hw` | `hardware/` (3D 프린팅 부품, 미로판·마커 도면) | - |
| `build` | 빌드 구성 (`CMakeLists.txt`, `core/bindings/`, `pyproject.toml`의 빌드 설정, `.clang-format`) | - |
| `docs` | `docs/` 문서 작업 (이때는 `type`도 보통 `docs`) | - |

루트 문서(`README.md`, `CONVENTIONS.md`, `COMMIT_RULES.md`)나 `.gitignore`만 고치는 커밋은 scope를 생략한다. (`docs: ...`, `chore: ...`)

바인딩(`core/bindings/`)에서 특정 모듈을 내보내는 부분만 고치면 `build` 대신 그 모듈의 scope를 쓴다. (`feat(sim): 거리맵 Python 바인딩 추가`)

### 작성자 표기

- 커밋 메시지와 PR 본문에 AI 도구가 작성했다는 표기를 넣지 않는다. `Co-Authored-By: Claude ...`, `Generated with Claude Code`, `🤖` 같은 서명·워터마크 줄을 쓰지 않는다.
- 커밋 작성자는 항상 그 커밋을 올리는 팀원 본인 계정이다. 도구로 만든 코드라도 커밋한 사람이 내용을 확인하고 책임진다.

## 3. PR 및 머지 [확정]

계획서의 약속("각자 맡은 기능은 상대가 한 번 검토한 뒤 합친다")에 따라, 작업 브랜치 → `dev`는 상대 검토를 머지 조건으로 둔다.

| 구간 | 셀프 머지 | 조건 |
|---|---|---|
| `feature/*` 등 → `dev` | ❌ 상대 1명 승인 필요 | PR 생성 필수, C++ 빌드(경고 없음)·`ctest`·`pytest` 통과, PR 본문에 작업 내용과 확인 방법 기재. C++이 아닌 언어로 새 기능을 만들면 사유 기재 ([`CONVENTIONS.md`](./CONVENTIONS.md) 1절) |
| `sim`·`env` 변경 → `dev` | ❌ 상대 1명 승인 필요 | 위 조건 + `ENV_VERSION` 갱신 여부와 두 정책 학습 조건에 주는 영향을 PR 본문에 기재 |
| `docs/*`, `chore/*` → `dev` | 허용 | 오탈자·서식처럼 내용 판단이 없는 변경만. 규칙·명세 변경은 승인 필요 |
| `dev` → `main` | 허용 | PR 생성 필수, 해당 관문의 확인 기준 통과, 머지 직후 태그 부착 |

- 상대가 하루 안에 검토하지 못하면 PR에 사유를 남기고 셀프 머지할 수 있다. 단 `sim`·`env` 변경은 예외 없이 승인을 받는다. 두 사람의 학습 조건이 함께 바뀌기 때문이다.
- 하나의 PR은 하나의 기능 또는 하나의 수정만 담는다.
- 되돌리기: 머지 후 동작이 깨지면 추가 수정보다 revert를 우선한다. `main`이 항상 실행 가능한 상태를 유지하는 것이 최우선이다.

## 4. 관문과 태그 [제안]

프로젝트 기간은 **2026.12.9 ~ 2026.12.31 (23일)** 이다. 일정과 관문 3개는 초안이며, 팀 합의 후 `[확정]`으로 바꾼다.

| 날짜 | 관문 | 동결 대상 | 확인 기준 | 태그 |
|---|---|---|---|---|
| 12.16 (수) | 관문 1 | 관측·행동 형식(`docs/obs_spec.md`), 보상 함수 형태 | 커리큘럼 1단계(벽 없는 판)에서 두 방식 모두 목표 도달 | `v0.1.0` |
| 12.23 (수) | 관문 2 | `ENV_VERSION`, 도메인 랜덤화 범위, 비교 실험 조건 | 실제 미로에서 시뮬레이션 성공률 90% 이상 (시드 3개 × 100회) | `v0.2.0` |
| 12.27 (일) | 관문 3 | 실제 로봇 인터페이스(`run_real`·IK·안전 기능), `real.yaml` | 실제 로봇 성공률 70% 이상 (100회) | `v0.3.0` |
| 12.31 (목) | 최종 | 전체 (제출본) | 비교 분석·데모 영상 완료 | `v1.0.0` |

동결 이후 변경 시 6절 변경 절차를 따르고, 영향 받는 모듈과 시험·실험 ID를 커밋 메시지에 함께 기록한다.

## 5. 강제(Git Hooks) 적용 방법 [제안]

규칙을 강제하는 훅은 아직 리포에 없다. 추가하면 버전 관리되는 `.githooks/`에 두고, **클론 후 한 번** 아래 명령으로 활성화한다.

```bash
git config core.hooksPath .githooks
```

추가할 훅:

- **`commit-msg`**: 커밋 메시지가 `<type>(<scope>): <subject>` 형식과 위 규칙(type 목록, scope 목록, 시험·실험 ID, subject 한글·마침표 금지)을 지키지 않거나, AI 도구 서명 줄(`Co-Authored-By: Claude`, `Generated with Claude Code` 등)이 들어 있으면 커밋을 거부한다.
- **`pre-commit`**: 현재 브랜치가 `main` 또는 `dev`이면 커밋을 거부하고 작업 브랜치를 만들라고 안내한다. 브랜치명이 1절 형식을 벗어나면 경고한다. `core/` 아래 C++ 파일이 스테이징돼 있으면 `clang-format --dry-run --Werror`로 포맷을 검사하고, `twintilt/`·`scripts/` 아래 `.py` 파일이 스테이징돼 있으면 `ruff check`와 `python -m pytest -q tests`를 돌려 실패하면 커밋을 거부한다. (C++ 빌드·`ctest`는 시간이 걸리므로 PR의 GitHub Actions에서 돌린다)

로컬 훅은 한 브랜치 안의 실수만 잡는다. 서로 다른 브랜치가 각자는 문제없다가 **병합 시점에** 깨지는 경우는 GitHub Actions(`.github/workflows/`)에서 PR마다 `dev`와 합친 상태로 테스트를 돌려 잡는다.

훅 스크립트를 추가·수정하면 변경 사유를 6절 변경 절차에 따라 기록한다.

## 6. 규칙 변경 절차

1. **제안**: 무엇을 어떤 이름으로 바꾸는지, 왜 지금 바꿔야 하는지 한 줄로 적는다. 취향 차이는 사유가 되지 않는다.
2. **확인**: 해당 이름/scope를 쓰는 C++·Python 코드, 바인딩, 설정 파일(`configs/`), 관측 명세(`docs/obs_spec.md`), 훅 스크립트를 모두 찾는다. 관측·행동 형식은 `obs_builder`(C++), 단일·멀티 환경(Python), `run_real`(C++)을 모두 확인한다.
3. **반영**: 코드와 `docs/obs_spec.md`, 이 문서와 `CONVENTIONS.md`를 같은 PR에서 함께 고친다. 문서를 나중에 고치면 반드시 어긋난다.
4. **기록**: 커밋 메시지에 영향 받는 범위와 관련 시험·실험 ID를 적는다.
