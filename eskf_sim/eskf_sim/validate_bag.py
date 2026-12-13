"""Validate one trial directory's bag; write validation.yaml and, if it passes, DONE.

    ros2 run eskf_sim validate_bag <trial_dir> [--tolerance 0.05] [--max-gt-gap 0.1]

Checks (between the trajectory 'start' and 'end' events, header stamps in sim time):
  * the player finished with status ok,
  * start and end markers are present on /trajectory/status,
  * per-topic rates within +-tolerance of the expected rates,
  * ground-truth gaps below max_gt_gap, no non-monotonic stamps,
  * all stamps are sim time (non-zero, inside the /clock range).
The pure check (``check_stats``) is unit-tested; reading uses rosbag2_py (ROS environment).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from eskf_odom import contracts as c

EXPECTED_HZ = {'/imu': 200.0, '/joint_states': 500.0, '/tb3/ground_truth/odom': 100.0,
               '/odom': 50.0, '/cmd_vel': 50.0}
STAMPED = ('/imu', '/joint_states', '/tb3/ground_truth/odom', '/odom', '/cmd_vel',
           '/cmd_vel_noisy', '/tb3/ground_truth/pose')


def read_bag(bag_dir: Path) -> dict:
    """Header stamps per topic, /clock range, and /trajectory/status events."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag_dir), storage_id='mcap'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}
    stamps = {t: [] for t in STAMPED}
    clock, events = [], []
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic in stamps:
            h = deserialize_message(data, types[topic]).header.stamp
            stamps[topic].append(h.sec + h.nanosec * 1e-9)
        elif topic == '/clock':
            m = deserialize_message(data, types[topic]).clock
            clock.append(m.sec + m.nanosec * 1e-9)
        elif topic == '/trajectory/status':
            events.append(json.loads(deserialize_message(data, types[topic]).data))
    return {'stamps': {k: np.array(v) for k, v in stamps.items()},
            'clock': (min(clock), max(clock)) if clock else (0.0, 0.0),
            'events': events, 'topics': sorted(types)}


def check_stats(stats: dict, player_status: str | None, tolerance: float = 0.05,
                max_gt_gap: float = 0.1) -> tuple[bool, list[str], dict]:
    problems, report = [], {}
    if player_status != 'ok':
        problems.append(f'player status {player_status!r}')
    ev = {e.get('event'): e for e in stats['events']}
    if 'start' not in ev or 'end' not in ev:
        problems.append('missing start/end marker on /trajectory/status')
        return False, problems, report
    t0, t1 = float(ev['start']['t']), float(ev['end']['t'])
    report['window_s'] = [t0, t1]
    cmin, cmax = stats['clock']
    for topic in STAMPED:
        t = stats['stamps'].get(topic, np.array([]))
        if topic in EXPECTED_HZ and t.size == 0:
            problems.append(f'{topic}: no messages')
            continue
        if t.size and (np.any(t <= 0) or t.min() < cmin - 1.0 or t.max() > cmax + 1.0):
            problems.append(f'{topic}: stamps not in sim time')
        if topic not in EXPECTED_HZ:
            continue
        w = t[(t >= t0) & (t <= t1)]
        rate = (w.size - 1) / (t1 - t0) if w.size > 1 else 0.0
        gaps = np.diff(w)
        r = {'rate_hz': round(float(rate), 2), 'expected_hz': EXPECTED_HZ[topic],
             'max_gap_s': round(float(gaps.max()), 4) if gaps.size else None,
             'nonmonotonic': int(np.sum(gaps < 0))}
        report[topic] = r
        if abs(rate / EXPECTED_HZ[topic] - 1.0) > tolerance:
            problems.append(f'{topic}: rate {rate:.1f} Hz vs expected {EXPECTED_HZ[topic]} Hz')
        if r['nonmonotonic']:
            problems.append(f'{topic}: {r["nonmonotonic"]} non-monotonic stamps')
        if topic == '/tb3/ground_truth/odom' and gaps.size and gaps.max() > max_gt_gap:
            problems.append(f'{topic}: gap {gaps.max():.3f} s > {max_gt_gap} s')
    return not problems, problems, report


def validate(trial_dir: Path, tolerance: float = 0.05, max_gt_gap: float = 0.1) -> bool:
    trial_dir = Path(trial_dir)
    pr = trial_dir / c.PLAYER_RESULT_FILE
    player_status = yaml.safe_load(pr.read_text()).get('status') if pr.exists() else None
    bag = trial_dir / c.BAG_DIR
    if not bag.exists():
        ok, problems, report = False, ['no bag directory'], {}
    else:
        ok, problems, report = check_stats(read_bag(bag), player_status, tolerance, max_gt_gap)
    (trial_dir / 'validation.yaml').write_text(yaml.safe_dump(
        {'ok': ok, 'problems': problems, 'report': report}, sort_keys=False))
    done = trial_dir / c.DONE_FILE
    if ok:
        done.write_text('ok\n')
    elif done.exists():
        done.unlink()
    return ok


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description='Validate a trial bag and mark it DONE.')
    ap.add_argument('trial_dir')
    ap.add_argument('--tolerance', type=float, default=0.05)
    ap.add_argument('--max-gt-gap', type=float, default=0.1)
    a = ap.parse_args(argv)
    ok = validate(Path(a.trial_dir), a.tolerance, a.max_gt_gap)
    print((Path(a.trial_dir) / 'validation.yaml').read_text())
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
