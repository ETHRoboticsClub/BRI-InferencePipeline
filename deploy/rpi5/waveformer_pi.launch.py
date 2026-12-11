"""ROS 2 Jazzy launch hooking hri_deployment (hand_ros) to WaveFormer INT8 inference.

Examples:
    ros2 launch ./waveformer_pi.launch.py
    ros2 launch ./waveformer_pi.launch.py sim:=true
    ros2 launch ./waveformer_pi.launch.py sim:=true enable_udp:=true udp_host:=192.168.137.1
"""

from __future__ import annotations

import pathlib

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

EDGE_ROOT = pathlib.Path(__file__).resolve().parent


def generate_launch_description() -> LaunchDescription:
    params = LaunchConfiguration("params_file")
    sim = ParameterValue(LaunchConfiguration("sim"), value_type=bool)
    mac = ParameterValue(LaunchConfiguration("mac"), value_type=str)

    def hand_node(executable: str, extra: dict | None = None) -> Node:
        return Node(
            package="hand_ros",
            executable=executable,
            name=executable,
            output="screen",
            parameters=[params] + ([extra] if extra else []),
        )

    waveformer_decoder = ExecuteProcess(
        cmd=[
            "/usr/bin/python3",
            str(EDGE_ROOT / "scripts" / "run_pi5_ros2.py"),
            "--ros-args",
            "-r",
            "__node:=emg_decoder",
            "-p",
            ["rate_hz:=", LaunchConfiguration("rate_hz")],
            "-p",
            ["threads:=", LaunchConfiguration("threads")],
            "-p",
            ["enable_udp:=", LaunchConfiguration("enable_udp")],
            "-p",
            ["udp_host:=", LaunchConfiguration("udp_host")],
            "-p",
            ["udp_port:=", LaunchConfiguration("udp_port")],
        ],
        output="screen",
        condition=IfCondition(LaunchConfiguration("decoder")),
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=PathJoinSubstitution([FindPackageShare("hand_ros"), "config", "params.yaml"]),
                description="Parameter file for hand_ros nodes",
            ),
            DeclareLaunchArgument("sim", default_value="false", description="Simulate Myo armband and servos"),
            DeclareLaunchArgument("mac", default_value="DC:9C:FE:88:60:AC", description="Myo MAC ('' = scan first)"),
            DeclareLaunchArgument("decoder", default_value="true", description="Launch WaveFormer emg_decoder"),
            DeclareLaunchArgument("rate_hz", default_value="20.0", description="WaveFormer /grip_prediction rate (Hz)"),
            DeclareLaunchArgument("threads", default_value="4", description="ONNX Runtime intra-op CPU threads"),
            DeclareLaunchArgument(
                "enable_udp",
                default_value="false",
                description="Also mirror 20f Shadow Hand controls via UDP to laptop",
            ),
            DeclareLaunchArgument("udp_host", default_value="192.168.137.1", description="Laptop Shadow Hand UDP IP"),
            DeclareLaunchArgument("udp_port", default_value="5005", description="Laptop Shadow Hand UDP port"),
            hand_node("emg_driver", {"simulate": sim, "mac": mac}),
            waveformer_decoder,
            hand_node("hand_controller"),
            hand_node("servo_driver", {"simulate": sim}),
        ]
    )
