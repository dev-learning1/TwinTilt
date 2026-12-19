#!/usr/bin/env python3
"""tilt_speed(core/apps/tilt_speed.cpp)가 저장한 CSV에서 판 기울기의 지연·추종을 계산한다.

    python scripts/analyze_tilt_speed.py rows.csv

CSV 열: t, cmd_pitch, cmd_roll [°], cam_a, cam_b (카메라가 본 판 기울기 [°], 앞뒤·좌우), cam_nx, cam_ny,
cam_age [s], late, cmdL1~6·cmdR1~6 (명령 관절 [°]), measL1~6·measR1~6 (측정 관절 [°]).
축마다 카메라 두 축 중 명령과 맞는 쪽을 보여 준다 (부호는 카메라 축 정의에 따라 뒤집혀 나올 수 있다).
지연은 명령을 시간 지연시켜 직선 맞춤 오차가 가장 작은 값이다. 지연 값에는 카메라 영상 지연이 섞여 있다.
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
