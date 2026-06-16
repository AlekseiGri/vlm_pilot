from launch import LaunchDescription
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch.substitutions import PathJoinSubstitution


def generate_launch_description():
    pkg_share = FindPackageShare("vlm_pilot")

    params = PathJoinSubstitution([pkg_share, "config", "pilot.yaml"])

    pilot = Node(
        package="vlm_pilot",
        executable="pilot_node",
        name="vlm_pilot",
        output="screen",
        parameters=[params],
    )

    return LaunchDescription([pilot])
