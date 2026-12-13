"""Read evaluation inputs: ground truth + markers from a trial bag, estimates from parquet.

Ground truth is the Gazebo OdometryPublisher topic (pose only; its twist reads ~2% low on
arcs, plan §6c.4). This is the only place ground truth is read.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from eskf_odom import contracts as c

from .se2 import yaw_from_quat

GT_TOPIC = '/tb3/ground_truth/odom'
STATUS_TOPIC = '/trajectory/status'


def _mcap_files(bag_dir: Path) -> list[Path]:
    files = sorted(Path(bag_dir).glob('*.mcap'))
    if not files:
        raise FileNotFoundError(f'no .mcap file in {bag_dir}')
    return files


def read_gt_and_markers(trial_dir: str | Path) -> tuple[pd.DataFrame, dict[str, float]]:
    """Ground-truth pose (t, x, y, theta; header stamps, sorted) and marker times by event."""
    from mcap_ros2.reader import read_ros2_messages

    rows, markers = [], {}
    for path in _mcap_files(Path(trial_dir) / c.BAG_DIR):
        for m in read_ros2_messages(str(path), topics=[GT_TOPIC, STATUS_TOPIC]):
            msg = m.ros_msg
            if m.channel.topic == GT_TOPIC:
                p, q = msg.pose.pose.position, msg.pose.pose.orientation
                rows.append((msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
                             p.x, p.y, q.x, q.y, q.z, q.w))
            else:
                d = json.loads(msg.data)
                if 'event' in d and 't' in d:
                    markers.setdefault(d['event'], float(d['t']))
    if not rows:
        raise ValueError(f'no {GT_TOPIC} messages in {trial_dir}')
    a = np.array(sorted(rows))
    gt = pd.DataFrame({'t': a[:, 0], 'x': a[:, 1], 'y': a[:, 2],
                       'theta': yaw_from_quat(a[:, 3], a[:, 4], a[:, 5], a[:, 6])})
    for need in ('start', 'end'):
        if need not in markers:
            raise ValueError(f'no {need!r} marker in {trial_dir}')
    return gt, markers


def load_estimates(trial_dir: str | Path, grid: str, ids=c.ALL_IDS) -> dict[str, pd.DataFrame]:
    out = {}
    for cid in ids:
        p = c.est_path(trial_dir, grid, cid)
        if p.exists():
            out[cid] = pd.read_parquet(p)
    if not out:
        raise FileNotFoundError(f'no estimates under {Path(trial_dir) / c.EST_DIR / grid}')
    return out
