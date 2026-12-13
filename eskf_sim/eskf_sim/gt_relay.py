"""Relay ground truth: /tb3/ground_truth/odom (nav_msgs/Odometry from Gazebo's OdometryPublisher)
-> /tb3/ground_truth/pose (geometry_msgs/PoseStamped), header stamp preserved.

The PoseStamped topic keeps compatibility with the labs' tooling. Evaluation only - never an
estimator input (contracts.GROUND_TRUTH_TOPICS).
"""
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data


class GtRelay(Node):
    def __init__(self):
        super().__init__('gt_relay')
        self.pub = self.create_publisher(PoseStamped, '/tb3/ground_truth/pose', 50)
        self.create_subscription(Odometry, '/tb3/ground_truth/odom', self.on_odom,
                                 qos_profile_sensor_data)

    def on_odom(self, msg: Odometry) -> None:
        out = PoseStamped()
        out.header = msg.header
        out.pose = msg.pose.pose
        self.pub.publish(out)


def main():
    rclpy.init()
    node = GtRelay()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
