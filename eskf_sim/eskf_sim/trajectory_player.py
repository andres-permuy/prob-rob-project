"""Play a trajectory YAML as /cmd_vel (TwistStamped) on sim time, with readiness gating.

Sequence:
  1. wait (wall timeout ``ready_timeout``) until: /clock is non-zero; /imu, /joint_states and
     /tb3/ground_truth/odom have each delivered a message; the bag recorder has subscribed to
     /trajectory/status.
  2. publish zero commands for ``settle_s`` (spawn settling; pre-start IMU calibration window).
  3. publish {"event": "start"} and play the segments; {"event": "segment"} at each switch.
  4. publish {"event": "end"}, keep commanding zero for ``tail_s``, write player_result.yaml, exit.
Exit code 0 on success, 1 on readiness timeout (the trial launch shuts down on player exit).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import rclpy
import yaml
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.clock import Clock as RosClock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import String

from eskf_sim.trajectory import load_trajectory, resolve_trajectory

STATUS_QOS = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE,
                        durability=DurabilityPolicy.TRANSIENT_LOCAL)


class TrajectoryPlayer(Node):
    def __init__(self):
        super().__init__('trajectory_player')
        p = self.declare_parameter
        p('trajectory', 'square_1m')
        p('result_file', '')
        p('ready_timeout', 90.0)
        p('require_recorder', True)
        g = lambda n: self.get_parameter(n).value
        self.traj = load_trajectory(resolve_trajectory(g('trajectory')))
        self.result_file = g('result_file')
        self.ready_timeout = float(g('ready_timeout'))
        self.require_recorder = bool(g('require_recorder'))

        self.seen = {'imu': False, 'joint_states': False, 'ground_truth': False, 'clock': False}
        self.create_subscription(Imu, '/imu', lambda m: self._saw('imu'), qos_profile_sensor_data)
        self.create_subscription(JointState, '/joint_states', lambda m: self._saw('joint_states'),
                                 qos_profile_sensor_data)
        self.create_subscription(Odometry, '/tb3/ground_truth/odom',
                                 lambda m: self._saw('ground_truth'), qos_profile_sensor_data)
        self.create_subscription(Clock, '/clock', self._on_clock, qos_profile_sensor_data)
        self.cmd_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.status_pub = self.create_publisher(String, '/trajectory/status', STATUS_QOS)

        self.phase = 'waiting'          # waiting -> settling -> playing -> tail -> done | failed
        self.wall0 = time.monotonic()
        self.t_ready = self.t_start = self.t_end = None
        self.wall_start = self.wall_end = None
        self.segment_idx = -1
        self.segment_starts: list[dict] = []
        self.timer = self.create_timer(1.0 / self.traj.rate_hz, self.tick)
        # steady (wall) clock: must fire even before /clock exists
        self.wait_timer = self.create_timer(0.1, self.check_ready,
                                            clock=RosClock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(
            f'trajectory {self.traj.name}: {len(self.traj.segments)} segments, '
            f'{self.traj.duration:.1f} s (+{self.traj.settle_s} settle, +{self.traj.tail_s} tail)')

    # ------------------------------------------------------------------ readiness
    def _saw(self, key):
        self.seen[key] = True

    def _on_clock(self, msg):
        if msg.clock.sec or msg.clock.nanosec:
            self.seen['clock'] = True

    def now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def check_ready(self):
        if self.phase != 'waiting':
            self.wait_timer.cancel()
            return
        recorder = (not self.require_recorder
                    or self.count_subscribers('/trajectory/status') >= 1)
        if all(self.seen.values()) and recorder and self.now_s() > 0.0:
            self.phase = 'settling'
            self.t_ready = self.now_s()
            self.status({'event': 'ready', 't': self.t_ready})
            self.get_logger().info(f'ready at sim t={self.t_ready:.3f}; settling {self.traj.settle_s} s')
        elif time.monotonic() - self.wall0 > self.ready_timeout:
            missing = [k for k, v in self.seen.items() if not v]
            if not recorder:
                missing.append('recorder')
            self.get_logger().error(f'not ready after {self.ready_timeout} s, missing: {missing}')
            self.finish('failed', reason=f'not ready: {missing}')

    # ------------------------------------------------------------------ playback
    def status(self, payload: dict) -> None:
        self.status_pub.publish(String(data=json.dumps(payload)))

    def send(self, v: float, w: float) -> None:
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_footprint'
        msg.twist.linear.x, msg.twist.angular.z = float(v), float(w)
        self.cmd_pub.publish(msg)

    def tick(self):
        if self.phase in ('waiting', 'done', 'failed'):
            return
        now = self.now_s()
        if self.phase == 'settling':
            if now - self.t_ready < self.traj.settle_s:
                self.send(0.0, 0.0)
                return
            self.phase, self.t_start, self.wall_start = 'playing', now, time.monotonic()
            self.status({'event': 'start', 't': now, 'trajectory': self.traj.name})
        if self.phase == 'playing':
            active = self.traj.command_at(now - self.t_start)
            if active is not None:
                i, seg = active
                if i != self.segment_idx:
                    self.segment_idx = i
                    rec = {'event': 'segment', 'index': i, 'label': seg.label, 't': now,
                           'v': seg.v, 'w': seg.w}
                    self.segment_starts.append(rec)
                    self.status(rec)
                self.send(seg.v, seg.w)
                return
            self.phase, self.t_end, self.wall_end = 'tail', now, time.monotonic()
            self.status({'event': 'end', 't': now})
        if self.phase == 'tail':
            self.send(0.0, 0.0)
            if now - self.t_end >= self.traj.tail_s:
                self.finish('ok')

    def finish(self, status: str, reason: str = '') -> None:
        self.phase = 'done' if status == 'ok' else 'failed'
        rtf = None
        if self.wall_start and self.wall_end and self.wall_end > self.wall_start:
            rtf = (self.t_end - self.t_start) / (self.wall_end - self.wall_start)
        result = {'status': status, 'reason': reason, 'trajectory': self.traj.name,
                  'trajectory_sha256': self.traj.sha256, 't_ready': self.t_ready,
                  't_start': self.t_start, 't_end': self.t_end, 'achieved_rtf': rtf,
                  'segments': self.segment_starts}
        if self.result_file:
            Path(self.result_file).write_text(yaml.safe_dump(result, sort_keys=False))
        self.get_logger().info(f'finished: {status} {reason} (rtf={rtf})')


def main():
    rclpy.init()
    node = TrajectoryPlayer()
    code = 1
    try:
        while rclpy.ok() and node.phase not in ('done', 'failed'):
            rclpy.spin_once(node, timeout_sec=0.05)
        code = 0 if node.phase == 'done' else 1
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    sys.exit(code)


if __name__ == '__main__':
    main()
