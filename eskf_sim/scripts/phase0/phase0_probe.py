#!/usr/bin/env python3
"""Phase 0 probe (milestone M1): drive a scripted motion and measure simulator facts.

Run against a live headless sim (see run_phase0.sh). Writes <out>/summary.json and raw.npz.

Checks: topic rates, sim-time stamps, achieved RTF, IMU gravity axis/sign and rest bias,
accelerometer sign on a forward step, step response vs. the Lab 4 lag model and the
DiffDrive 1.0 m/s^2 limit, ground-truth reference point during spin, IMU lever arm,
gyro sign/scale, encoder vs. ground-truth velocity, /odom vs. ground-truth drift (slip).
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, JointState

R_WHEEL = 0.033
SEPARATION = 0.287

# (label, duration [s sim], v [m/s], w [rad/s])
SEQUENCE = [
    ('settle', 3.0, 0.0, 0.0),
    ('step_v', 4.0, 0.2, 0.0),
    ('stop1', 3.0, 0.0, 0.0),
    ('spin', 10.0, 0.0, 1.0),
    ('stop2', 2.0, 0.0, 0.0),
    ('arc', 10.0, 0.2, 0.5),
    ('stop3', 2.0, 0.0, 0.0),
]


def stamp(msg_header):
    return msg_header.stamp.sec + msg_header.stamp.nanosec * 1e-9


def yaw_rp(q):
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))
    return yaw, roll, pitch


class Probe(Node):
    def __init__(self):
        super().__init__('phase0_probe', parameter_overrides=[
            Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.data = {k: [] for k in ('imu', 'js', 'odom', 'gt', 'clock', 'cmd')}
        self.recv_wall = {k: [] for k in self.data}
        self.create_subscription(Imu, '/imu', self.on_imu, qos_profile_sensor_data)
        self.create_subscription(JointState, '/joint_states', self.on_js, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/tb3/ground_truth/odom', self.on_gt, qos_profile_sensor_data)
        self.create_subscription(Clock, '/clock', self.on_clock, qos_profile_sensor_data)
        self.pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.t_start = None
        self.segments = []
        self.done = False
        self.timer = self.create_timer(0.02, self.tick)

    # ------------------------------------------------------------------ recording
    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _rec(self, key, row):
        self.data[key].append(row)
        self.recv_wall[key].append(time.monotonic())

    def on_clock(self, m):
        self._rec('clock', (m.clock.sec + m.clock.nanosec * 1e-9,))

    def on_imu(self, m):
        q = m.orientation
        self._rec('imu', (stamp(m.header), self._now(),
                          m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z,
                          m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z,
                          q.x, q.y, q.z, q.w, m.angular_velocity_covariance[8]))
        self.imu_frame = m.header.frame_id

    def on_js(self, m):
        try:
            r = m.name.index('wheel_right_joint')
            l = m.name.index('wheel_left_joint')
            self._rec('js', (stamp(m.header), self._now(), m.velocity[r], m.velocity[l],
                             m.position[r], m.position[l]))
        except (ValueError, IndexError):
            pass

    def _odom_row(self, m):
        p, q, tw = m.pose.pose.position, m.pose.pose.orientation, m.twist.twist
        yaw, roll, pitch = yaw_rp(q)
        return (stamp(m.header), self._now(), p.x, p.y, p.z, yaw, roll, pitch,
                tw.linear.x, tw.linear.y, tw.angular.z)

    def on_odom(self, m):
        self._rec('odom', self._odom_row(m))

    def on_gt(self, m):
        self._rec('gt', self._odom_row(m))
        self.gt_frames = (m.header.frame_id, m.child_frame_id)

    # ------------------------------------------------------------------ driving
    def ready(self):
        return all(len(self.data[k]) > 5 for k in ('imu', 'js', 'gt', 'clock')) and self._now() > 1.0

    def tick(self):
        if self.done:
            return
        now = self._now()
        if self.t_start is None:
            if not self.ready():
                return
            self.t_start = now
            self.wall_start = time.monotonic()
            self.get_logger().info(f'ready at sim t={now:.3f}; starting sequence')
        elapsed = now - self.t_start
        end = self.t_start
        for label, dur, v, w in SEQUENCE:
            seg_start, end = end, end + dur
            if now < end:
                break
        else:
            self.done = True
            self.wall_end = time.monotonic()
            self.t_end = now
            self.publish(0.0, 0.0, now)
            return
        if not self.segments or self.segments[-1][0] != label:
            self.segments.append((label, seg_start, end))
            self.get_logger().info(f't={elapsed:5.2f}: {label}')
        self.publish(v, w, now)

    def publish(self, v, w, now):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_footprint'
        msg.twist.linear.x = v
        msg.twist.angular.z = w
        self.pub.publish(msg)
        self._rec('cmd', (now, v, w))


# ---------------------------------------------------------------------- analysis
def seg(arr, t0, t1, col=0):
    return arr[(arr[:, col] >= t0) & (arr[:, col] < t1)]


def rise_times(t, v, v_final, t_cmd):
    """Time after t_cmd to reach 10/63/90 % of v_final."""
    out = {}
    for frac in (0.1, 0.63, 0.9):
        idx = np.nonzero(v >= frac * v_final)[0]
        out[f't{int(frac * 100)}'] = float(t[idx[0]] - t_cmd) if idx.size else None
    return out


def anchored_disp(rows, t0, t1):
    """Displacement over [t0, t1] expressed in the frame of the pose at t0 (x, y, yaw)."""
    s = seg(rows, t0, t1)
    if len(s) < 2:
        return None
    x0, y0, th0 = s[0, 2], s[0, 3], s[0, 5]
    dx, dy = s[-1, 2] - x0, s[-1, 3] - y0
    c, sn = math.cos(-th0), math.sin(-th0)
    dth = math.atan2(math.sin(s[-1, 5] - th0), math.cos(s[-1, 5] - th0))
    return np.array([c * dx - sn * dy, sn * dx + c * dy, dth])


def analyze(p: Probe) -> dict:
    A = {k: np.array(v, dtype=float) for k, v in p.data.items() if v}
    S = {lab: (t0, t1) for lab, t0, t1 in p.segments}
    res = {'segments': {k: [round(a, 3), round(b, 3)] for k, (a, b) in S.items()}}

    # rates (header stamps) and stamp sanity
    clock = A['clock'][:, 0]
    rates, stamps_ok = {}, {}
    for key in ('imu', 'js', 'odom', 'gt'):
        t = A[key][:, 0]
        rates[key] = float((len(t) - 1) / (t[-1] - t[0])) if len(t) > 1 else None
        stamps_ok[key] = bool(np.all(t > 0) and t.min() >= clock.min() - 1 and t.max() <= clock.max() + 1)
        dt = np.diff(t)
        res.setdefault('stamp_gaps_max_s', {})[key] = float(dt.max()) if dt.size else None
        res.setdefault('nonmonotonic', {})[key] = int(np.sum(dt <= 0))
        # stamp -> receive latency in sim time
        res.setdefault('recv_minus_stamp_median_s', {})[key] = float(np.median(A[key][:, 1] - t))
    res['rates_hz'] = rates
    res['stamps_in_sim_time'] = stamps_ok
    res['achieved_rtf'] = float((p.t_end - p.t_start) / (p.wall_end - p.wall_start))

    imu, js, odom, gt = A['imu'], A['js'], A['odom'], A['gt']
    res['gt_frames'] = list(getattr(p, 'gt_frames', ('?', '?')))
    res['imu_frame'] = getattr(p, 'imu_frame', '?')

    # --- rest
    t0, t1 = S['settle']
    r = seg(imu, t0 + 0.5, t1)
    res['imu_rest'] = {
        'accel_mean_xyz': r[:, 5:8].mean(0).round(4).tolist(),
        'accel_std_xyz': r[:, 5:8].std(0).round(5).tolist(),
        'gyro_mean_xyz': r[:, 2:5].mean(0).round(6).tolist(),
        'gyro_std_z': float(r[:, 4].std()),
        'orientation_quat_mean': r[:, 8:12].mean(0).round(4).tolist(),
        'msg_gyro_cov_zz': float(r[0, 12]),
    }
    g = seg(gt, t0 + 0.5, t1)
    res['gt_rest'] = {'xyz': g[-1, 2:5].round(4).tolist(), 'yaw_roll_pitch': g[-1, 5:8].round(5).tolist()}
    o = seg(odom, t0 + 0.5, t1)
    res['odom_rest'] = {'xy': o[-1, 2:4].round(4).tolist(), 'yaw': round(float(o[-1, 5]), 5)}

    # --- step response (forward 0.2 m/s)
    t0, t1 = S['step_v']
    v_cmd = 0.2
    g = seg(gt, t0 - 0.2, t1)
    o = seg(odom, t0 - 0.2, t1)
    j = seg(js, t0 - 0.2, t1)
    v_enc = R_WHEEL * (j[:, 2] + j[:, 3]) / 2
    steady = seg(gt, t1 - 1.5, t1)[:, 8].mean()
    tau_v = 0.0367  # Lab 4
    res['step_v'] = {
        'cmd': v_cmd,
        'gt_steady_v': float(steady),
        'gain_gt': float(steady / v_cmd),
        'gt_rise': rise_times(g[:, 0], g[:, 8], steady, t0),
        'odom_rise': rise_times(o[:, 0], o[:, 8], steady, t0),
        'enc_rise': rise_times(j[:, 0], v_enc, steady, t0),
        'lab4_lag_model_t90': tau_v,  # a = 0.1^(dt/tau) -> 90 % at t = tau
        'accel_limited_t90': 0.9 * v_cmd / 1.0,
        'imu_accel_x_mean_first_0.25s': float(seg(imu, t0, t0 + 0.25)[:, 5].mean()),
        'imu_accel_x_peak': float(seg(imu, t0, t0 + 0.5)[:, 5].max()),
        'gt_peak_dvdt': float(np.max(np.diff(g[:, 8]) / np.maximum(np.diff(g[:, 0]), 1e-6))),
    }

    # --- spin in place at 1 rad/s
    t0, t1 = S['spin']
    g = seg(gt, t0 + 1.0, t1)
    xy = g[:, 2:4]
    r_ = seg(imu, t0 + 1.0, t1)
    j = seg(js, t0 + 1.0, t1)
    w_gt = g[:, 10].mean()
    g_on = seg(gt, t0 - 0.2, t0 + 1.0)
    rest_ax = res['imu_rest']['accel_mean_xyz'][0]
    res['spin'] = {
        'gt_w_rise': rise_times(g_on[:, 0], g_on[:, 10], 1.0, t0),
        'gt_peak_dwdt': float(np.max(np.diff(g_on[:, 10]) / np.maximum(np.diff(g_on[:, 0]), 1e-6))),
        'lab4_lag_model_w_t90': 0.0212,
        'implied_lever_arm_x_tilt_corrected_m': float(-(r_[:, 5].mean() - rest_ax) / w_gt ** 2),
        'gt_xy_excursion_max_m': float(np.max(np.linalg.norm(xy - xy.mean(0), axis=1))),
        'gt_xy_radius_mean_m': float(np.mean(np.linalg.norm(xy - xy.mean(0), axis=1))),
        'gt_w_mean': float(w_gt),
        'gyro_z_mean': float(r_[:, 4].mean()),
        'gyro_over_gt': float(r_[:, 4].mean() / w_gt),
        'imu_accel_xy_mean': r_[:, 5:7].mean(0).round(5).tolist(),
        'imu_accel_xy_std': r_[:, 5:7].std(0).round(5).tolist(),
        'implied_lever_arm_x_m': float(-r_[:, 5].mean() / w_gt ** 2),
        'enc_w_mean': float((R_WHEEL * (j[:, 2] - j[:, 3]) / SEPARATION).mean()),
        'enc_w_over_gt': float((R_WHEEL * (j[:, 2] - j[:, 3]) / SEPARATION).mean() / w_gt),
    }

    # --- arc: /odom vs ground truth drift, encoder vs gt velocities
    t0, t1 = S['arc']
    d_gt = anchored_disp(gt, t0, t1)
    d_od = anchored_disp(odom, t0, t1)
    g = seg(gt, t0 + 1.0, t1)
    j = seg(js, t0 + 1.0, t1)
    res['arc'] = {
        'gt_disp_xy_yaw': d_gt.round(4).tolist(),
        'odom_disp_xy_yaw': d_od.round(4).tolist(),
        'odom_minus_gt_pos_m': float(np.linalg.norm(d_od[:2] - d_gt[:2])),
        'odom_minus_gt_yaw_rad': float(math.atan2(math.sin(d_od[2] - d_gt[2]), math.cos(d_od[2] - d_gt[2]))),
        'gt_v_mean': float(g[:, 8].mean()), 'gt_w_mean': float(g[:, 10].mean()),
        'enc_v_mean': float((R_WHEEL * (j[:, 2] + j[:, 3]) / 2).mean()),
        'enc_w_mean': float((R_WHEEL * (j[:, 2] - j[:, 3]) / SEPARATION).mean()),
        'gt_lateral_v_mean': float(g[:, 9].mean()),
        'gt_max_abs_roll_pitch': float(np.abs(seg(gt, t0, t1)[:, 6:8]).max()),
    }
    return res, A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--timeout', type=float, default=240.0, help='wall seconds')
    args, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    probe = Probe()
    deadline = time.monotonic() + args.timeout
    try:
        while rclpy.ok() and not probe.done and time.monotonic() < deadline:
            rclpy.spin_once(probe, timeout_sec=0.05)
    finally:
        pass
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not probe.done:
        counts = {k: len(v) for k, v in probe.data.items()}
        (out / 'summary.json').write_text(json.dumps({'error': 'timeout', 'counts': counts}, indent=2))
        print(json.dumps({'error': 'timeout', 'counts': counts}))
        sys.exit(1)
    res, A = analyze(probe)
    (out / 'summary.json').write_text(json.dumps(res, indent=2))
    np.savez_compressed(out / 'raw.npz', **A)
    print(json.dumps(res, indent=2))
    probe.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
