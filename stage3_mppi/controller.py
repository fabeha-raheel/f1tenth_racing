"""ROS 2 Jazzy node: thin wrapper around StageDriver. Entry point: ros2 run stage3_mppi controller"""
import math
import os
import time

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Int32, String

from .driver import StageDriver


class Stage3Controller(Node):
    def __init__(self):
        super().__init__("stage3_mppi_controller")
        mode = os.environ.get("F1TENTH_MODE", "race")
        data_dir = os.environ.get("F1TENTH_DATA_DIR", "")
        self.driver = StageDriver(mode, data_dir, log=lambda s: self.get_logger().info(s))
        self._ang = None
        self._ang_key = None
        fast = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        self.pub = self.create_publisher(AckermannDriveStamped, "/drive", 10)
        self.create_subscription(LaserScan, "/scan", self.on_scan, fast)
        self.create_subscription(Odometry, "/ego_racecar/odom", self.on_odom, fast)
        self.create_subscription(Bool, "/ego_racecar/collision", lambda m: self.driver.on_collision(m.data), 10)
        self.create_subscription(String, "/competition/race_status",
                                 lambda m: self.driver.on_status(m.data == "RACING"), 10)
        self.create_subscription(Int32, "/competition/lap_count", lambda m: self.driver.on_lap_count(m.data), 10)
        # start moving immediately (before the first scan arrives)
        self.create_timer(0.5, self.watchdog)
        self._last_pub = 0.0

    def on_odom(self, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        p = m.pose.pose.position
        self.driver.on_odom(p.x, p.y, yaw, m.twist.twist.linear.x)

    def on_scan(self, scan):
        key = (len(scan.ranges), scan.angle_min, scan.angle_increment)
        if key != self._ang_key:
            self._ang = scan.angle_min + np.arange(len(scan.ranges)) * scan.angle_increment
            self._ang_key = key
        rmax = scan.range_max if scan.range_max > 0 else 30.0
        steer, speed = self.driver.on_scan(np.asarray(scan.ranges, dtype=float), self._ang, rmax, time.monotonic())
        self.send(steer, speed)

    def send(self, steer, speed):
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.drive.steering_angle = float(steer)
        msg.drive.speed = float(speed)
        self.pub.publish(msg)
        self._last_pub = time.monotonic()

    def watchdog(self):
        """If no scan has arrived for a while, creep forward so the 30 s start rule can never be missed."""
        if time.monotonic() - self._last_pub > 1.0:
            self.send(0.0, 1.0)


def main():
    rclpy.init()
    node = Stage3Controller()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        try:
            node.destroy_node()
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
