from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    bridge_arg = DeclareLaunchArgument("bridge_address", default_value="127.0.0.1:50071")
    step_hz_arg = DeclareLaunchArgument("step_hz", default_value="20.0")
    substeps_arg = DeclareLaunchArgument("substeps", default_value="10")

    bridge_node = Node(
        package="minicar_ros2",
        executable="minicar_ros2_node",
        name="minicar_ros2_node",
        output="screen",
        parameters=[
            {
                "bridge_address": LaunchConfiguration("bridge_address"),
                "step_hz": LaunchConfiguration("step_hz"),
                "substeps": LaunchConfiguration("substeps"),
            }
        ],
    )
    return LaunchDescription([bridge_arg, step_hz_arg, substeps_arg, bridge_node])
