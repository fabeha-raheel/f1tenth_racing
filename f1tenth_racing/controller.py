"""ROS 2 Jazzy node: thin wrapper around Driver. Entry point: ros2 run f1tenth_racing controller

Inputs : /scan (LaserScan), /ego_racecar/odom (Odometry), /ego_racecar/collision (Bool, optional)
Output : /drive (AckermannDriveStamped) at 100 Hz from a timer (tracking loop, < 1 ms);
         the planning loop (LiDAR, mapping, MPPI) runs at 20 Hz in its own thread.
Mode   : F1TENTH_MODE=practice|race (default race), files in F1TENTH_DATA_DIR."""
import math
import os
import sys
import threading
import time

# one thread per numerical library: never take CPU away from the simulator (real-time rule)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from ackermann_msgs.msg import AckermannDriveStamped  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from sensor_msgs.msg import LaserScan  # noqa: E402
from std_msgs.msg import Bool, Int32  # noqa: E402

from .driver import Driver  # noqa: E402


class RacingController(Node):
    def __init__(self):
        super().__init__("f1tenth_racing_controller")
        mode = os.environ.get("F1TENTH_MODE", "race")
        data_dir = os.environ.get("F1TENTH_DATA_DIR", "")
        self.driver = Driver(mode, data_dir, log=lambda s: self.get_logger().info(s))
        self._ang = None
        self._ang_key = None
        sensor = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        self.pub = self.create_publisher(AckermannDriveStamped, "/drive", 10)
        self.create_subscription(LaserScan, "/scan", self.on_scan, sensor)
        self.create_subscription(Odometry, "/ego_racecar/odom", self.on_odom, sensor)
        self.create_subscription(Bool, "/ego_racecar/collision", lambda m: self.driver.on_collision(m.data), 10)
        self.create_subscription(Int32, "/competition/lap_count", self.on_lap, 10)
        self._laps = 0
        self.create_timer(1.0 / self.driver.p.fast_hz, self.tick)
        self._last_log = 0.0
        sys.setswitchinterval(0.0005)          # the 100 Hz loop must not wait long for the GIL
        self._planner = threading.Thread(target=self._plan_loop, daemon=True)
        self._planner.start()

    def _plan_loop(self):
        period = 1.0 / self.driver.p.plan_hz
        while rclpy.ok():
            t0 = time.monotonic()
            try:
                self.driver.plan(t0)
            except Exception as ex:            # never stop planning because of a bug
                self.get_logger().error(f"planner error: {ex!r}")
            time.sleep(max(period - (time.monotonic() - t0), 0.002))

    def on_odom(self, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        p, tw = m.pose.pose.position, m.twist.twist
        self.driver.on_odom(p.x, p.y, yaw, tw.linear.x, tw.linear.y, tw.angular.z, time.monotonic())

    def on_scan(self, scan):
        key = (len(scan.ranges), scan.angle_min, scan.angle_increment)
        if key != self._ang_key:
            self._ang = scan.angle_min + np.arange(len(scan.ranges)) * scan.angle_increment
            self._ang_key = key
        rmax = scan.range_max if scan.range_max > 0 else 30.0
        self.driver.on_scan(np.asarray(scan.ranges, dtype=float), self._ang, rmax, time.monotonic())

    def on_lap(self, m):
        if m.data != self._laps:
            self._laps = m.data
            self.get_logger().info(f"race monitor: lap {m.data}")

    def tick(self):
        now = time.monotonic()
        try:
            steer, speed = self.driver.step(now)
        except Exception as ex:            # never stop publishing because of a bug
            self.get_logger().error(f"driver error: {ex!r}")
            steer, speed = 0.0, 0.5
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.drive.steering_angle = float(steer)
        msg.drive.speed = float(speed)
        self.pub.publish(msg)
        if now - self._last_log > 5.0:
            self._last_log = now
            i = self.driver.info
            self.get_logger().info(f"{i.get('state', '-')} v {speed:.1f} (plan {i.get('vref', 0):.1f}) "
                                   f"mppi {i.get('ms', 0):.0f} ms K {i.get('K', 0)}")


def main():
    rclpy.init()
    node = RacingController()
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
