"""FR5 2대의 ROS 2 드라이버를 namespace별로 띄운다.

    ros2 launch twintilt_bringup fr5_dual.launch.py                 # configs/real.yaml의 로봇 전부
    ros2 launch twintilt_bringup fr5_dual.launch.py robots:=robot1  # 한 대만
    ros2 launch twintilt_bringup fr5_dual.launch.py config:=<경로>

- 설정: configs/local/real.yaml이 있으면 그것을, 없으면 configs/real.yaml을 읽는다 (fr5 항목).
- 드라이버마다 /<namespace>/nonrt_state_data(상태), /<namespace>/fairino_remote_command_service(명령)가 생긴다.
- 드라이버가 시작할 때 로봇에 보내는 것은 SDK 연결과 상태 전송 설정뿐이고, 로봇을 움직이는 명령은 없다.
- 한 로봇에는 한 PC의 드라이버만 붙인다. 두 PC가 같은 로봇에 붙으면 명령이 섞인다.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _repo_root() -> Path | None:
    # setup_fr5_driver.sh가 --symlink-install로 빌드하므로 실제 파일은 리포의 ros/twintilt_bringup/launch/에 있다
    here = Path(os.path.realpath(__file__))
    root = here.parents[3]
    return root if (root / "configs").is_dir() else None


def _default_config() -> str:
    root = _repo_root()
    if root is None:
        return ""
    local = root / "configs" / "local" / "real.yaml"
    return str(local if local.is_file() else root / "configs" / "real.yaml")


def _launch_drivers(context, *args, **kwargs):
    config_path = LaunchConfiguration("config").perform(context)
    if not config_path:
        raise RuntimeError(
            "설정 파일을 찾지 못했다. config:=<configs/real.yaml 경로>를 넘긴다"
        )
    with open(config_path, encoding="utf-8") as f:
        fr5 = yaml.safe_load(f)["fr5"]

    wanted = LaunchConfiguration("robots").perform(context)
    selected = {name.strip() for name in wanted.split(",") if name.strip()}
    robots = [r for r in fr5["robots"] if not selected or r["namespace"] in selected]
    unknown = selected - {r["namespace"] for r in fr5["robots"]}
    if unknown:
        raise RuntimeError(f"{config_path}에 없는 로봇: {sorted(unknown)}")

    return [
        Node(
            package=fr5["driver_package"],
            executable="ros2_cmd_server",
            namespace=robot["namespace"],
            parameters=[{"robot_ip": str(robot["ip"])}],
            output="screen",
        )
        for robot in robots
    ]


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "config",
                default_value=_default_config(),
                description="실제 로봇 설정 yaml (fr5 항목)",
            ),
            DeclareLaunchArgument(
                "robots",
                default_value="",
                description="띄울 로봇 namespace (쉼표로 구분). 비우면 전부",
            ),
            OpaqueFunction(function=_launch_drivers),
        ]
    )
