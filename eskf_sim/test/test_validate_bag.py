"""Tests for the pure bag-validation logic."""
import numpy as np

from eskf_sim.validate_bag import check_stats


def make_stats(t0=10.0, t1=40.0, gt_gap_at=None, drop_imu=0.0):
    def stream(hz, start=5.0, end=45.0):
        return np.arange(start, end, 1.0 / hz)
    imu = stream(200.0)
    if drop_imu:
        keep = np.random.default_rng(0).random(imu.size) > drop_imu
        imu = imu[keep]
    gt = stream(100.0)
    if gt_gap_at is not None:
        gt = gt[(gt < gt_gap_at) | (gt > gt_gap_at + 0.3)]
    return {'stamps': {'/imu': imu, '/joint_states': stream(500.0), '/tb3/ground_truth/odom': gt,
                       '/odom': stream(50.0), '/cmd_vel': stream(50.0),
                       '/cmd_vel_noisy': stream(50.0), '/tb3/ground_truth/pose': gt},
            'clock': (0.0, 46.0),
            'events': [{'event': 'ready', 't': 7.0}, {'event': 'start', 't': t0},
                       {'event': 'end', 't': t1}]}


def test_clean_trial_passes():
    ok, problems, report = check_stats(make_stats(), 'ok')
    assert ok, problems
    assert abs(report['/imu']['rate_hz'] - 200.0) < 1.0


def test_failures_are_reported():
    assert not check_stats(make_stats(), 'failed')[0]
    ok, problems, _ = check_stats(make_stats(gt_gap_at=20.0), 'ok')
    assert not ok and any('gap' in p for p in problems)
    ok, problems, _ = check_stats(make_stats(drop_imu=0.1), 'ok')
    assert not ok and any('/imu: rate' in p for p in problems)
    s = make_stats()
    s['events'] = s['events'][:2]
    assert not check_stats(s, 'ok')[0]
    s = make_stats()
    s['stamps']['/odom'] = s['stamps']['/odom'] + 1e6           # wall-clock stamps
    ok, problems, _ = check_stats(s, 'ok')
    assert not ok and any('sim time' in p for p in problems)
