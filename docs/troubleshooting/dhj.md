# 트러블슈팅 기록 (dhj)

형식은 [`CONVENTIONS.md`](../../CONVENTIONS.md) 10.2절을 따른다. ID는 [`postwo.md`](./postwo.md)와 겹치지 않게 이어서 붙인다.

| ID | 제목 | 심각도 | 상태 |
|---|---|---|---|
| TS-CONTROL-02 | `plate_ctl`이 끝날 때 가끔 비정상 종료하거나 출력이 깨짐 | MINOR | RESOLVED |

---

## TS-CONTROL-02: `plate_ctl`이 끝날 때 가끔 비정상 종료하거나 출력이 깨짐

- 날짜: 2026.12.26
- 심각도 / 상태: MINOR / RESOLVED
- 증상: 실물에서 판을 내려놓은 뒤 `plate_ctl status`가 `corrupted double-linked list`를 내고 꺼졌고 상태 출력도 나오지 않았다. 다시 실행하니 정상이었다. 이어서 실행한 `plate_ctl release`는 출력한 arm_l의 IP 글자가 깨졌다. 두 번 모두 팔과 그리퍼는 명령대로 움직였다.
- 원인 (확인됨): `FRRobot::RPC`는 로봇 상태를 계속 받는 스레드를 분리(detach)해서 띄운다. `FRRobot`의 소멸자는 이 스레드를 멈추지 않고, 스레드가 쓰는 메모리만 해제한다. `plate_ctl`과 `tilt_speed`는 팔 객체가 `Run`의 지역 변수라, `main`의 `std::_Exit`에 닿기 전에 소멸자가 실행된다. 그 사이 스레드가 해제된 메모리를 쓴다. 메모리 검사 도구(ASan)가 가리킨 위치도 SDK의 `FRCNDEClient::RecvRobotStateThread`였다.
- 해결: 두 프로그램의 팔 객체를 `static`으로 바꿔 소멸자를 부르지 않는다 (`core/apps/plate_ctl/main.cpp`, `core/apps/tilt_speed/main.cpp`의 `Run`). `run_real`은 12.21부터 이렇게 되어 있어 해당하지 않는다.
- 해결 판단 근거: PC 안의 가짜 로봇 서버(127.0.0.x)에 연결해, 문제가 드러나도록 `_Exit` 직전에 0.2초를 넣고 비교했다.

  | 프로그램 | 고치기 전 비정상 종료 | 고친 뒤 비정상 종료 |
  |---|---|---|
  | `plate_ctl status` | 40/40 | 0/40 |
  | `tilt_speed plan` | 40/40 | 0/40 |

  고치기 전 `tilt_speed`에서는 실물과 같은 `corrupted double-linked list`도 나왔다. 0.2초를 넣지 않으면 고치기 전 `plate_ctl`도 40회 모두 정상이었다. 그래서 실제로는 가끔만 나타난다.
- 영향: 동작이 끝난 뒤에 생기므로 정상적으로 끝난 이동이나 그리퍼 명령은 바뀌지 않는다. 결과나 오류 메시지가 사라지거나, 성공했는데 실패로 끝날 수 있다. 고치기 전 빌드를 쓰다가 이상하게 꺼지면 같은 명령을 바로 반복하지 않고 `plate_ctl status`로 높이와 그리퍼부터 확인한다. `move`를 반복하면 판이 한 번 더 움직인다.
- 실물 확인 (12.26): 고친 `plate_ctl`의 `session`으로 상태 확인, 잡기, 들기, 내리기, 놓기를 했고 비정상 종료나 글자 깨짐은 없었다. 원래 가끔만 나타나던 문제라, 고쳐졌다는 근거는 위의 가짜 서버 비교다. `tilt_speed`는 고친 뒤 실물에서 실행하지 않았다.
- 남은 것: IP 글자 깨짐은 똑같이 재현하지 못했다 (깨진 위치와 시점은 이 원인과 맞는다).
- 참고: [`TS-BUILD-02`](./postwo.md)와 코드 주석은 비정상 종료를 `CloseRPC` 때문이라고 적었지만, SDK의 소멸자는 `CloseRPC`를 부르지 않는다. 확인한 SDK는 `libfairino` 2.4.0이다.
