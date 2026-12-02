from glob import glob
import os
from setuptools import find_packages, setup

package_name = "minicar_ros2"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="wackyky",
    maintainer_email="wackyky@example.com",
    description="ROS 2 Jazzy bridge for MiniCarTwin UE5 Lockstep simulation",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "minicar_ros2_node = minicar_ros2.minicar_ros2_node:main",
        ],
    },
)
