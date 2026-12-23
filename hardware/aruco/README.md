# ArUco 마커

천장 카메라 영상에서 판 자세를 구하는 데 쓴다 (계획서 기능 13, `core/src/vision/board_pose.cpp`).

| 항목 | 값 |
|---|---|
| 사전 | `DICT_4X4_50` |
| ID | 0 ~ 3 |
| 크기 | 마커 한 변 30 mm (흰 여백 5 mm 포함 40 mm) |

| ID | 붙이는 모서리 (위에서 본 기준, `docs/obs_spec.md` 판 좌표계) |
|---|---|
| 0 | 왼쪽 위 (-X, +Y) |
| 1 | 오른쪽 위 (+X, +Y) |
| 2 | 오른쪽 아래 (+X, -Y) |
| 3 | 왼쪽 아래 (-X, -Y) |

- `aruco_markers_A4.pdf`: 인쇄용 (300 dpi). **실제 크기(100%)** 로 인쇄하고 아래 막대가 100 mm인지 확인한다
- `aruco_4x4_50_id*.png`: 마커별 이미지 (크기 조정용)
- 마커 그림의 위쪽이 판의 +Y를 보게 붙인다. 돌려 붙였으면 `configs/board_markers.yaml`의 `yaw_deg`에 적는다
- 붙인 뒤 마커 한 변의 길이와 각 마커 중심의 판 좌표(x, y, z)를 실측해 `configs/board_markers.yaml`에 적는다
