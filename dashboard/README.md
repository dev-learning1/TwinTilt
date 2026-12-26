# TwinTilt 대시보드

FR5 양팔 미로판의 상태를 보여 주는 **읽기 전용** 화면이다. React 18 + TypeScript + Vite.

> **라이브 트윈 화면은 실물 로봇의 지금 상태**를 MuJoCo로 그린다. 로봇에 명령을 보내지 않으며, 신호가 없으면 없다고 알린다.
> **실물 기록 화면은 `run_real`이 남긴 기록**(`captures/run_real/`)을 다시 그린다. 이 화면도 로봇에 연결하지 않는다.
> **학습 기록 화면은 실제 TensorBoard 기록**(`runs/`)이다.

## 라이브 트윈 화면

로봇 쪽 프로그램(`run_real go`, `plate_ctl`, `live_reader`)이 UDP 8766으로 보내는 값을 그대로 그린다. 물리를 계산하지 않는다.
메시지 형식은 `twintilt/sim/live_twin.py`에 있다.

| 화면 | 값 |
|---|---|
| 두 팔 | 측정한 관절각 |
| 그리퍼 | 열린 정도 |
| 판 | 두 그리퍼가 물면(`gripper_motiondone` 2) 손을 따라 움직이고, 놓으면 놓은 자리에 남는다. 기울기는 IMU, 없으면 관절각으로 계산한다 |
| 공 | 카메라가 찾은 위치 (`run_real`, `plate_ctl session`). 못 찾으면 그리지 않는다 |
| 위에서 본 판 | 실제 카메라 화면. `run_real`과 `plate_ctl session`이 보낸다. 없으면 MuJoCo 그림 위에 "카메라 신호 없음"을 띄운다 |

- 잡지 않은 판의 위치는 재지 않는다. 처음에는 실물에서 잰 받침 위치에 수평으로 그리며, 손으로 옮긴 것은 반영되지 않는다. 신호가 끊겼다가 돌아왔을 때 판을 잡고 있지 않으면 다시 받침 위에 그린다.
- 공의 모습은 두 가지를 보기 좋게 고쳐 그린다 (실물 기록 화면도 같다). 표시하는 좌표와 정책이 받는 값은 바꾸지 않는다.
  - 카메라로 잰 위치는 벽 쪽으로 몇 mm 벗어날 수 있다. 벽에 파고들면 벽에 닿는 자리에 그린다.
  - 출구에 0.2초 머물거나 출구 근처에서 안 보이게 되면 구멍으로 떨어지는 모습을 그린다. 떨어지는 속도는 실제보다 느리다.
- 기본은 이 PC 안(127.0.0.1)의 신호만 받는다. 로봇을 다른 PC에서 움직일 때는 두 PC를 같은 네트워크에 두고 아래처럼 켠다. 지정한 PC의 신호만 받는다.

  ```bash
  TWINTILT_LIVE_FROM=<로봇 쪽 PC의 IP> npm run dev                            # 대시보드를 보는 PC
  ./build/core/apps/run_real go --live-host <대시보드 PC의 IP> <나머지 인자>   # 로봇 쪽 PC
  ```

- 로봇 없이 볼 때는 화면을 연 채로 `python scripts/live_twin_demo.py`를 실행한다. 지어낸 값으로 판을 잡고, 들고, 기울이고, 내려놓는다.

## 정책 시뮬레이션 (`/?source=sim`)

`/?source=sim`을 열면 `scripts/mujoco_bridge.py`가 자동으로 뜬다
(`server/mujocoApi.js`). `runs/`에서 지금 `ENV_VERSION`으로 학습한 정책 중 커리큘럼 단계가 가장 높고
가장 최근인 best(PPO `best.zip`, MAPPO `best.pt`)가 학습 환경에서 실제 미로(3단계)를 풀고,
FR5 두 팔 모델이 그 판 자세를 IK로 따라간다. 1·2단계만 학습한 정책은 그 단계의 미로를 푼다.
팔의 움직임은 표시용이며 물리 계산이 아니다.
EGL 오프스크린 렌더링이 필요하다. 보는 화면이 없으면 멈춘다.

보고 싶은 정책을 고르려면 실행할 때 파일을 준다. 학습 중인 실행의 정책이 골라지는 것을 피할 때도 쓴다.

```bash
TWINTILT_POLICY=$PWD/../runs/ppo/env-v3/<실행>/checkpoints/best.zip npm run dev
```

`?source=mock`은 MuJoCo 없이 모의 데이터로 그리는 이전 화면이다
(`?mode=shadow`, `?conn=disconnected`는 모의 화면에서만 동작한다).

## 실물 기록 화면

`captures/run_real/<실행>/`의 `episodes.csv`와 `ep<번호>_cycles.csv`를 읽어 한 판씩 MuJoCo로 다시 그린다.
실행과 판을 고르고, 멈추거나 원하는 시각으로 옮길 수 있다. 새로 기록한 실행은 10초 안에 목록에 나온다.
`captures/`는 git에 없으므로 기록한 PC에서만 볼 수 있다.

- 팔은 측정한 관절각, 판 기울기는 IMU, 공은 카메라로 추정한 위치다. 물리를 계산하지 않는다.
- `run_real --video`로 기록한 판은 "위에서 본 판"에 실제 카메라 영상(`ep<번호>.avi`)이 나온다. 그 순간 공 위치를 구한 카메라 프레임을 보여 주므로 MuJoCo 화면과 시각이 맞는다. 영상이 없는 판은 MuJoCo 화면이 나온다.
- 팔 배치는 실측값(`IkControllerConfig.real`)이라 정책 시뮬레이션과 다르다.
- 판의 높이와 위치는 재지 않으므로 두 손의 가운데에 그린다.
- 바닥과 팔 아래 받침은 표시용이다. 그리퍼 모델이 실물보다 13 mm 짧아 손끝이 손잡이보다 조금 위에 보인다.

## 학습 기록 보관

학습 기록 화면이 열려 있으면 15초마다 `scripts/sync_dashboard_history.py`가 `runs/`의 새 기록을
`~/TwinTilt-history/`(환경 변수 `TWINTILT_HISTORY`)에 복사한다. 여기서는 아무것도 지우지 않으므로
`runs/`를 지워도 그래프가 남는다. 체크포인트는 복사하지 않는다.

**화면을 열지 않은 동안 만들고 지운 실행은 보관되지 않는다.** `runs/`를 지우기 전에 한 번 실행한다.

```bash
python scripts/sync_dashboard_history.py
```

`/api/history`는 `npm run dev`와 `npm run preview`에서만 동작한다 (`server/historyApi.js`).

## 실행

```bash
cd dashboard
npm ci            # package-lock.json에 적힌 버전 그대로 설치
npm run dev       # http://127.0.0.1:8080/ (라이브), /replay.html (실물 기록), /history.html (학습 기록)
npm test          # 계산·페이지 시험
npm run build     # 타입 검사 후 dist/ 생성
```

라이브 화면의 상태는 주소 query로 바꾼다.

| 이름 | 값 (첫 값이 기본) |
|---|---|
| `source` | `real` (실물), `sim` (학습한 정책의 시뮬레이션), `mock` (모의 데이터) |
| `mode` | `mirror`, `shadow` |
| `conn` | `connected`, `reconnecting`, `disconnected` (끊기면 마지막 프레임에서 멈춘다) |
| `camera` | `oblique`, `top`, `free` |
| `arms`, `animate` | `0`이면 끔 |

## 구조

| 폴더 | 내용 |
|---|---|
| `src/domain/` | 데이터와 계산 클래스 (React를 쓰지 않는다) |
| `src/hooks/` | 타이머, 시점 조작 |
| `src/components/` | 공통 부품. `live/`, `history/`, `twin/`(3D) |
| `src/pages/` | 부품을 배치하고 데이터를 나눠 주는 페이지 |
| `styles/` | 공통(`base.css`)과 페이지별 CSS |

실제 데이터를 붙일 때는 `TwinSource`(`src/domain/types.ts`)를 구현한 클래스를 만들어
`src/main-live.tsx`에서 바꿔 끼운다.
