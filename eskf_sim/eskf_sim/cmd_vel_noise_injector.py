"""Republish /cmd_vel -> /cmd_vel_noisy with seeded actuation noise.

Derived from prob-rob-lab ``cmd_vel_noise_injector.py`` (MIT); see command_noise.py for fixes.
If no input arrives for ``timeout`` seconds (sim time), a zero command is sent at
``publish_rate_hz`` (robot safety stop, as in the original).
"""
import numpy as np
import rclpy
from geometry_msgs.msg import TwistStamped
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from eskf_sim.command_noise import noisy_command


class CmdVelNoiseInjector(Node):
    def __init__(self):
        super().__init__('cmd_vel_noise_injector')
        p = self.declare_parameter
        p('input_topic', '/cmd_vel')
        p('output_topic', '/cmd_vel_noisy')
        p('publish_rate_hz', 30.0)
        p('std_v', 0.0)
        p('std_w', 0.0)
        p('v_max', 0.26)
        p('w_max', 1.82)
        p('noise_when_stopped', False)
        p('timeout', 1.0)
        p('seed', 0)
        g = lambda n: self.get_parameter(n).value
        self.std_v, self.std_w = float(g('std_v')), float(g('std_w'))
        self.v_max, self.w_max = float(g('v_max')), float(g('w_max'))
        self.noise_when_stopped = bool(g('noise_when_stopped'))
        self.timeout = Duration(seconds=float(g('timeout')))
        self.rng = np.random.default_rng(int(g('seed')))
        self.last_in = None
        self.pub = self.create_publisher(TwistStamped, g('output_topic'), 10)
        self.create_subscription(TwistStamped, g('input_topic'), self.on_cmd, 10)
        self.create_timer(1.0 / max(float(g('publish_rate_hz')), 1.0), self.heartbeat)
        self.get_logger().info(f'std_v={self.std_v} std_w={self.std_w} seed={int(g("seed"))}')

    def on_cmd(self, msg: TwistStamped) -> None:
        self.last_in = self.get_clock().now()
        self.publish(msg.header, msg.twist.linear.x, msg.twist.angular.z)

    def heartbeat(self) -> None:
        now = self.get_clock().now()
        if self.last_in is None or now - self.last_in > self.timeout:
            msg = TwistStamped()
            msg.header.stamp = now.to_msg()
            msg.header.frame_id = 'base_footprint'
            self.publish(msg.header, 0.0, 0.0)

    def publish(self, header, v, w) -> None:
        out = TwistStamped()
        out.header = header
        out.twist.linear.x, out.twist.angular.z = noisy_command(
            v, w, self.rng, self.std_v, self.std_w, self.v_max, self.w_max,
            self.noise_when_stopped)
        self.pub.publish(out)


def main():
    rclpy.init()
    node = CmdVelNoiseInjector()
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
