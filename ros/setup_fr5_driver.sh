#!/usr/bin/env bash
# FR5 ROS 2 드라이버를 받아 TwinTilt patch를 적용하고, twintilt_bringup과 함께 빌드한다.
#
#   ros/setup_fr5_driver.sh          # 처음 한 번, 그리고 patch나 bringup이 바뀌었을 때
#   source ros/ws/install/setup.bash
#   ros2 launch twintilt_bringup fr5_dual.launch.py
#
# - 드라이버: FAIR-INNOVATION/frcobot_ros2를 ros/fr5_driver.repos의 커밋으로 고정해 받는다. 필요한 패키지만 sparse checkout한다.
# - patch: ros/patches/*.patch (로봇 IP를 robot_ip 파라미터로 받기, 공유 메모리 이름을 로봇마다 다르게)
# - 작업공간: ros/ws/ (git 제외). 지우고 다시 실행하면 처음부터 다시 만든다.
# - 필요: ROS 2 Humble, sudo apt install -y ros-humble-hardware-interface
set -euo pipefail

# 로봇 웹 버전 v3.9.7 (두 대 모두, 12.11 확인)에 맞는 패키지. 로봇 소프트웨어를 올리면 함께 바꾼다
DRIVER_PACKAGE="fairino_hardware_v3_9_7"

ROS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="${ROS_DIR}/ws"
SRC="${WS}/src/frcobot_ros2"
PATCH="${ROS_DIR}/patches/${DRIVER_PACKAGE}.patch"
REPOS_FILE="${ROS_DIR}/fr5_driver.repos"

# 저장소 주소와 고정 커밋은 ros/fr5_driver.repos (vcstool 형식)에서 읽는다
read -r DRIVER_REPO DRIVER_COMMIT < <(/usr/bin/python3 -I - "${REPOS_FILE}" <<'PY'
import sys, yaml
repo = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))["repositories"]["frcobot_ros2"]
print(repo["url"], repo["version"])
PY
)
if [[ ! "${DRIVER_COMMIT}" =~ ^[0-9a-f]{40}$ ]]; then
  echo "${REPOS_FILE}의 version은 40자리 커밋 해시여야 합니다: ${DRIVER_COMMIT}" >&2
  exit 1
fi

if [[ ! -f /opt/ros/humble/setup.bash ]]; then
  echo "ROS 2 Humble이 없습니다 (/opt/ros/humble)." >&2
  exit 1
fi
if [[ ! -d /opt/ros/humble/share/hardware_interface ]]; then
  echo "ros-humble-hardware-interface가 없습니다: sudo apt install -y ros-humble-hardware-interface" >&2
  exit 1
fi

# 1) 드라이버 받기 (고정 커밋, 필요한 패키지만)
if [[ ! -d "${SRC}/.git" ]]; then
  mkdir -p "${WS}/src"
  git clone --filter=blob:none --no-checkout "${DRIVER_REPO}" "${SRC}"
  git -C "${SRC}" sparse-checkout set fairino_msgs "${DRIVER_PACKAGE}"
  git -C "${SRC}" fetch --quiet origin "${DRIVER_COMMIT}" 2>/dev/null || true
  git -C "${SRC}" checkout --quiet "${DRIVER_COMMIT}"
elif [[ "$(git -C "${SRC}" rev-parse HEAD)" != "${DRIVER_COMMIT}" ]]; then
  git -C "${SRC}" fetch --quiet origin "${DRIVER_COMMIT}" 2>/dev/null || true
  if ! git -C "${SRC}" diff --quiet; then
    echo "${SRC}에 변경(patch 포함)이 있어 고정 커밋으로 바꿀 수 없습니다. ros/ws를 지우고 다시 실행하세요." >&2
    exit 1
  fi
  git -C "${SRC}" checkout --quiet "${DRIVER_COMMIT}"
fi

# 2) patch 적용 (이미 적용돼 있으면 건너뛴다)
if git -C "${SRC}" apply --reverse --check "${PATCH}" 2>/dev/null; then
  echo "patch 이미 적용됨: $(basename "${PATCH}")"
else
  git -C "${SRC}" apply "${PATCH}"
  echo "patch 적용: $(basename "${PATCH}")"
fi

# 공식 저장소는 libfairino.so·libfairino.so.2를 심볼릭 링크가 아니라 대상 이름만 적힌 텍스트 파일로 올려 두었다.
# 빌드된 드라이버가 이 폴더를 먼저 찾으므로, 그대로 두면 install/setup.bash 없이 실행할 때 "file too short"로 실패한다
LIBDIR="${SRC}/${DRIVER_PACKAGE}/libfairino/lib"
for link in libfairino.so libfairino.so.2; do
  if [[ -f "${LIBDIR}/${link}" && ! -L "${LIBDIR}/${link}" && $(stat -c %s "${LIBDIR}/${link}") -lt 100 ]]; then
    target="$(tr -d '[:space:]' < "${LIBDIR}/${link}")"
    ln -sfn "${target}" "${LIBDIR}/${link}"
  fi
done

# 3) 빌드: 드라이버 + twintilt_bringup. --symlink-install이라 configs/real.yaml 수정이 바로 반영된다
# ROS 밖 Python 환경(PYTHONPATH, venv)이 colcon에 섞이지 않게 비운다
unset PYTHONPATH VIRTUAL_ENV
set +u
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
set -u
cd "${WS}"
colcon build --symlink-install \
  --base-paths "${WS}/src" "${ROS_DIR}/twintilt_bringup" \
  --packages-select fairino_msgs "${DRIVER_PACKAGE}" twintilt_bringup \
  --cmake-args -DCMAKE_BUILD_TYPE=Release

echo
echo "완료. 실행:"
echo "  source ${WS}/install/setup.bash"
echo "  ros2 launch twintilt_bringup fr5_dual.launch.py"
