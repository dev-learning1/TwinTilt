#!/usr/bin/env python3
"""tilt_speed(core/apps/tilt_speed.cpp)가 저장한 CSV에서 판 기울기의 지연·추종을 계산한다.

    python scripts/analyze_tilt_speed.py rows.csv

CSV 열: t, cmd_pitch, cmd_roll [°], cam_a, cam_b (카메라가 본 판 기울기 [°], 앞뒤·좌우), cam_nx, cam_ny,
cam_age [s], late, cmdL1~6·cmdR1~6 (명령 관절 [°]), measL1~6·measR1~6 (측정 관절 [°]).
축마다 카메라 두 축 중 명령과 맞는 쪽을 보여 준다 (부호는 카메라 축 정의에 따라 뒤집혀 나올 수 있다).
지연은 명령을 시간 지연시켜 직선 맞춤 오차가 가장 작은 값이다. 지연 값에는 카메라 영상 지연이 섞여 있다.
--imu로 시험했으면 imu_pitch_f, imu_roll_f [°, PC 상보 필터 판 기울기, 영점 빠짐], imu_board_pitch·imu_board_roll [°, 보드 안 필터],
imu_ax~az·imu_gx~gz (원값), imu_age [s] 열이 더 있다. imu_age는 PC가 그 줄을 받은 뒤 지난 시간이라 보드 안 지연과 USB 지연은 들어 있지 않다.
"""
import sys

import numpy as np
def load(p):
    h = open(p).readline().strip().split(","); d = np.genfromtxt(p, delimiter=",", skip_header=1)
    return {k: d[:, i] for i, k in enumerate(h)}
def lag_fit(t, cmd, y, max_lag=0.4):
    best = (1e9, 0, 1)
    for l in np.arange(0, max_lag, 0.002):
        c = np.interp(t - l, t, cmd, left=cmd[0])
        A = np.vstack([c, np.ones_like(c)]).T; g, off = np.linalg.lstsq(A, y, rcond=None)[0]
        e = np.sqrt(np.mean((y - (g * c + off)) ** 2))
        if e < best[0]: best = (e, l, g)
    return best  # rmse, lag, gain
d = load(sys.argv[1]); t = d["t"]
print(f"주기 {len(t)} 늦음 {int(d['late'].sum())} 카메라 지연(읽은 값 나이) 평균 {np.mean(d['cam_age'])*1000:.0f} ms 최대 {np.max(d['cam_age'])*1000:.0f} ms")
for ax in ("pitch", "roll"):
    cmd = d["cmd_" + ax]
    if np.ptp(cmd) < 0.5: continue
    print(f"[{ax}] 명령 범위 {cmd.min():+.2f}~{cmd.max():+.2f}°, 최대 명령 속도 {np.max(np.abs(np.gradient(cmd, t))):.1f}°/s")
    for cam in ("cam_a", "cam_b"):
        y = d[cam]; r = np.corrcoef(np.interp(t - 0.09, t, cmd), y)[0, 1]
        rm, lag, g = lag_fit(t, cmd, y)
        print(f"  {cam}: 상관 {r:+.2f}, 범위 {y.min():+.2f}~{y.max():+.2f}°, 맞춤 지연 {lag*1000:.0f} ms 이득 {g:+.2f} 오차 {rm:.3f}°")
    # 관절: 가장 많이 움직인 관절의 명령 → 측정 지연
    for arm, side in (("L", "arm_l"), ("R", "arm_r")):
        rng = [np.ptp(d[f"cmd{arm}{k}"]) for k in range(1, 7)]; k = int(np.argmax(rng)) + 1
        rm, lag, g = lag_fit(t, d[f"cmd{arm}{k}"], d[f"meas{arm}{k}"])
        print(f"  {side} J{k}: 명령→측정 지연 {lag*1000:.0f} ms 이득 {g:.3f} 오차 {rm:.3f}°")

if "imu_pitch_f" in d:
    # imu_pitch_f, imu_roll_f: 상보 필터가 낸 판 기울기 (영점이 이미 빠져 있고 명령과 같은 부호)
    # imu_board_*: 보드 안 Madgwick 필터 각도 (비교용, 시작 0.3초 평균을 0점으로 뺀다)
    n0 = max(1, int(np.searchsorted(t, 0.3)))
    print(f"IMU 지연(받은 뒤 나이) 평균 {np.mean(d['imu_age'])*1000:.0f} ms 최대 {np.max(d['imu_age'])*1000:.0f} ms")
    series = {"imu_pitch_f": d["imu_pitch_f"], "imu_roll_f": d["imu_roll_f"],
              "imu_board_pitch": d["imu_board_pitch"] - np.mean(d["imu_board_pitch"][:n0]),
              "imu_board_roll": d["imu_board_roll"] - np.mean(d["imu_board_roll"][:n0])}
    for ax in ("pitch", "roll"):
        cmd = d["cmd_" + ax]
        if np.ptp(cmd) < 0.5: continue
        print(f"[{ax}] IMU")
        for k, y in series.items():
            r = np.corrcoef(np.interp(t - 0.09, t, cmd), y)[0, 1]
            rm, lag, g = lag_fit(t, cmd, y)
            print(f"  {k}: 상관 {r:+.2f}, 범위 {y.min():+.2f}~{y.max():+.2f}°, 맞춤 지연 {lag*1000:.0f} ms 이득 {g:+.2f} 오차 {rm:.3f}°")
        for cam in ("cam_a", "cam_b"):
            for k in ("imu_pitch_f", "imu_roll_f"):
                if abs(np.corrcoef(d[cam], series[k])[0, 1]) < 0.9: continue
                rm, lag, g = lag_fit(t, series[k], d[cam] - np.mean(d[cam][:n0]))
                print(f"  {cam} 대 {k}: 카메라가 IMU보다 {lag*1000:.0f} ms 늦음, 이득 {g:+.2f}, 오차 {rm:.3f}°")
