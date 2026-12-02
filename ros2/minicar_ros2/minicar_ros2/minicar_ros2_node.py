"""ROS 2 Jazzy bridge node between MiniCarTwin Lockstep gRPC and ROS 2 topics."""

from __future__ import annotations

import json
import math
import struct
from typing import Any

from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, Imu, LaserScan
from tf2_ros import TransformBroadcaster

try:
    from rosgraph_msgs.msg import Clock
except ImportError:  # pragma: no cover
    Clock = None


def sim_time_to_msg(sim_time_s: float) -> Time:
    sec = int(math.floor(max(0.0, sim_time_s)))
    nanosec = int(round((max(0.0, sim_time_s) - sec) * 1e9))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    msg = Time()
    msg.sec = sec
    msg.nanosec = nanosec
    return msg


def twist_to_bicycle_cmd(
    linear_x: float,
    angular_z: float,
    wheelbase_m: float = 0.26,
    max_steer_rad: float = math.radians(28.0),
) -> tuple[float, float]:
    """Convert Twist (v, yaw_rate) to bicycle (speed_mps, steer_rad)."""
    if abs(angular_z) < 1e-6:
        return float(linear_x), 0.0
    v_eff = linear_x if abs(linear_x) >= 0.1 else math.copysign(0.1, linear_x if linear_x != 0.0 else 1.0)
    steer = math.atan2(angular_z * wheelbase_m, v_eff)
    steer = max(-max_steer_rad, min(max_steer_rad, steer))
    return float(linear_x), float(steer)


def obs_to_odom_msg(obs: Any, frame_id: str = "odom", child_frame_id: str = "base_link") -> Odometry:
    msg = Odometry()
    msg.header.stamp = sim_time_to_msg(obs.sim_time)
    msg.header.frame_id = frame_id
    msg.child_frame_id = child_frame_id
    msg.pose.pose.position.x = float(obs.x)
    msg.pose.pose.position.y = float(obs.y)
    msg.pose.pose.position.z = 0.0
    half_yaw = 0.5 * float(obs.yaw)
    msg.pose.pose.orientation.x = 0.0
    msg.pose.pose.orientation.y = 0.0
    msg.pose.pose.orientation.z = math.sin(half_yaw)
    msg.pose.pose.orientation.w = math.cos(half_yaw)
    msg.twist.twist.linear.x = float(obs.speed)
    return msg


def obs_to_image_msg(obs: Any, frame_id: str = "camera_optical_frame") -> Image | None:
    if not obs.img_rgb or obs.img_width <= 0 or obs.img_height <= 0:
        return None
    msg = Image()
    msg.header.stamp = sim_time_to_msg(obs.sim_time)
    msg.header.frame_id = frame_id
    msg.height = int(obs.img_height)
    msg.width = int(obs.img_width)
    msg.encoding = "rgb8"
    msg.is_bigendian = 0
    msg.step = int(obs.img_width) * 3
    msg.data = bytes(obs.img_rgb)
    return msg


def build_camera_info_msg(
    sim_time_s: float,
    width: int = 640,
    height: int = 480,
    fx: float = 320.0,
    fy: float = 320.0,
    cx: float = 320.0,
    cy: float = 240.0,
    frame_id: str = "camera_optical_frame",
) -> CameraInfo:
    msg = CameraInfo()
    msg.header.stamp = sim_time_to_msg(sim_time_s)
    msg.header.frame_id = frame_id
    msg.width = width
    msg.height = height
    msg.distortion_model = "plumb_bob"
    msg.d = [0.0, 0.0, 0.0, 0.0, 0.0]
    msg.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
    msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    msg.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    return msg


class MiniCarBridgeNode(Node):
    """Steps the UE5 Lockstep bridge at fixed rate and publishes /odom + /camera/*."""

    def __init__(self, client: Any = None) -> None:
        super().__init__("minicar_ros2_node")
        self.declare_parameter("bridge_address", "127.0.0.1:50071")
        self.declare_parameter("step_hz", 20.0)
        self.declare_parameter("substeps", 10)
        self.declare_parameter("wheelbase_m", 0.26)

        self._wheelbase_m = float(self.get_parameter("wheelbase_m").value)
        self._substeps = int(self.get_parameter("substeps").value)
        self._step_hz = float(self.get_parameter("step_hz").value)
        self._cmd_speed = 0.0
        self._cmd_steer = 0.0

        if client is None:
            from twin_common.lockstep import TwinLockstepClient

            addr = str(self.get_parameter("bridge_address").value)
            client = TwinLockstepClient(address=addr)
        self._client = client

        self._odom_pub = self.create_publisher(Odometry, "/odom", 10)
        self._img_pub = self.create_publisher(Image, "/camera/image_raw", 10)
        self._info_pub = self.create_publisher(CameraInfo, "/camera/camera_info", 10)
        self._scan_pub = self.create_publisher(LaserScan, "/scan", 10)
        self._imu_pub = self.create_publisher(Imu, "/imu", 10)
        self._clock_pub = self.create_publisher(Clock, "/clock", 10) if Clock is not None else None
        self._tf_broadcaster = TransformBroadcaster(self)
        self._cmd_sub = self.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, 10)
        self._timer = self.create_timer(1.0 / max(1.0, self._step_hz), self._on_timer)

    def _on_cmd_vel(self, msg: Twist) -> None:
        self._cmd_speed, self._cmd_steer = twist_to_bicycle_cmd(
            msg.linear.x, msg.angular.z, wheelbase_m=self._wheelbase_m
        )

    def _on_timer(self) -> None:
        self.step_once()

    def step_once(self) -> Any:
        try:
            obs = self._client.step_and_observe(
                speed_mps=self._cmd_speed,
                steer_rad=self._cmd_steer,
                num_steps=self._substeps,
                capture_camera=True,
                capture_scan=True,
            )
        except TypeError:
            obs = self._client.step_and_observe(
                speed_mps=self._cmd_speed,
                steer_rad=self._cmd_steer,
                num_steps=self._substeps,
                capture_camera=True,
            )
        odom = obs_to_odom_msg(obs)
        self._odom_pub.publish(odom)

        if self._clock_pub is not None and Clock is not None:
            clk = Clock()
            clk.clock = sim_time_to_msg(obs.sim_time)
            self._clock_pub.publish(clk)

        tf_msg = TransformStamped()
        tf_msg.header = odom.header
        tf_msg.child_frame_id = odom.child_frame_id
        tf_msg.transform.translation.x = odom.pose.pose.position.x
        tf_msg.transform.translation.y = odom.pose.pose.position.y
        tf_msg.transform.rotation = odom.pose.pose.orientation
        self._tf_broadcaster.sendTransform(tf_msg)

        img = obs_to_image_msg(obs)
        if img is not None:
            self._img_pub.publish(img)
            self._info_pub.publish(build_camera_info_msg(obs.sim_time, img.width, img.height))

        scan_count = int(getattr(obs, "scan_count", 0))
        scan_bytes = getattr(obs, "scan_ranges_f32", b"")
        if scan_count > 0 and len(scan_bytes) >= scan_count * 4:
            ranges = list(struct.unpack(f"<{scan_count}f", scan_bytes[: scan_count * 4]))
            scan = LaserScan()
            scan.header.stamp = sim_time_to_msg(obs.sim_time)
            scan.header.frame_id = "laser_link"
            scan.angle_min = math.radians(-135.0)
            scan.angle_max = math.radians(135.0)
            scan.angle_increment = math.radians(270.0 / max(1, scan_count - 1))
            scan.range_min = 0.05
            scan.range_max = 8.0
            scan.ranges = ranges
            self._scan_pub.publish(scan)

        metrics_raw = getattr(obs, "metrics_json", "")
        if metrics_raw:
            try:
                m = json.loads(metrics_raw)
            except ValueError:
                m = {}
            if isinstance(m, dict):
                imu = Imu()
                imu.header.stamp = sim_time_to_msg(obs.sim_time)
                imu.header.frame_id = "imu_link"
                imu.orientation = odom.pose.pose.orientation
                imu.angular_velocity.z = float(m.get("imu_yaw_rate", 0.0))
                imu.linear_acceleration.x = float(m.get("imu_ax", 0.0))
                imu.linear_acceleration.y = float(m.get("imu_ay", 0.0))
                imu.linear_acceleration.z = 9.81
                self._imu_pub.publish(imu)
        return obs


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = MiniCarBridgeNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
