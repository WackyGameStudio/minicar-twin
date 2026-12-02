"""Unit + ROS 2 pub/sub verification tests for minicar_ros2 (no live UE5 required)."""

from dataclasses import dataclass
import math
import time

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import rclpy
from sensor_msgs.msg import CameraInfo, Image

from minicar_ros2.minicar_ros2_node import MiniCarBridgeNode, twist_to_bicycle_cmd


@dataclass
class FakeObs:
    sim_time: float
    x: float
    y: float
    yaw: float
    speed: float
    steer_angle: float
    img_width: int
    img_height: int
    img_rgb: bytes


class FakeLockstepClient:
    def __init__(self) -> None:
        self.t = 0.0
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.commands: list[tuple[float, float]] = []

    def step_and_observe(
        self,
        *,
        speed_mps: float,
        steer_rad: float,
        num_steps: int = 10,
        capture_camera: bool = True,
    ) -> FakeObs:
        self.commands.append((speed_mps, steer_rad))
        dt = num_steps * 0.005
        self.t += dt
        self.x += speed_mps * math.cos(self.yaw) * dt
        self.y += speed_mps * math.sin(self.yaw) * dt
        self.yaw += (speed_mps / 0.26) * math.tan(steer_rad) * dt
        rgb = bytes([120, 140, 160] * (16 * 12)) if capture_camera else b""
        return FakeObs(
            sim_time=self.t,
            x=self.x,
            y=self.y,
            yaw=self.yaw,
            speed=speed_mps,
            steer_angle=steer_rad,
            img_width=16 if capture_camera else 0,
            img_height=12 if capture_camera else 0,
            img_rgb=rgb,
        )


def test_twist_to_bicycle_conversion():
    speed, steer = twist_to_bicycle_cmd(0.8, 0.8 / 1.0, wheelbase_m=0.26)
    assert math.isclose(speed, 0.8)
    assert math.isclose(steer, math.atan(0.26), rel_tol=1e-5)

    _, clamped = twist_to_bicycle_cmd(0.5, 5.0, wheelbase_m=0.26)
    assert math.isclose(clamped, math.radians(28.0), rel_tol=1e-6)


def test_minicar_bridge_publishes_odom_image_and_applies_cmd_vel():
    rclpy.init()
    fake = FakeLockstepClient()
    bridge = MiniCarBridgeNode(client=fake)
    probe = rclpy.create_node("minicar_test_probe")

    odoms: list[Odometry] = []
    images: list[Image] = []
    infos: list[CameraInfo] = []

    probe.create_subscription(Odometry, "/odom", odoms.append, 10)
    probe.create_subscription(Image, "/camera/image_raw", images.append, 10)
    probe.create_subscription(CameraInfo, "/camera/camera_info", infos.append, 10)
    cmd_pub = probe.create_publisher(Twist, "/cmd_vel", 10)

    try:
        twist = Twist()
        twist.linear.x = 0.6
        twist.angular.z = 0.3
        for _ in range(3):
            cmd_pub.publish(twist)
            rclpy.spin_once(bridge, timeout_sec=0.05)
            rclpy.spin_once(probe, timeout_sec=0.05)
            time.sleep(0.02)

        bridge.step_once()
        for _ in range(5):
            rclpy.spin_once(probe, timeout_sec=0.05)

        assert len(odoms) >= 1
        assert len(images) >= 1
        assert len(infos) >= 1
        assert images[-1].encoding == "rgb8"
        assert len(images[-1].data) == 16 * 12 * 3
        assert any(abs(spd - 0.6) < 1e-6 and str_a > 0.0 for spd, str_a in fake.commands)
    finally:
        probe.destroy_node()
        bridge.destroy_node()
        rclpy.shutdown()
