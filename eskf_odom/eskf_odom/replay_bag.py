"""Offline replay: one trial bag -> est_<cfg>.parquet for all six configs (+ /odom baseline).

    python -m eskf_odom.replay_bag <trial_dir> [--enc-std 0.0] [--imu-noise-scale 1.0]
                                   [--set common.noise.x=y ...] [--configs enc_cv,...]

ROS-free: reads mcap with ``mcap_ros2`` (schemas are embedded in the bag) and needs
pandas + pyarrow to write parquet. Ground-truth topics are never read here
(contracts.GROUND_TRUTH_TOPICS); evaluation joins them later.

Event handling: all /cmd_vel, /imu and /joint_states messages are sorted by header stamp
(ties: cmd, imu, joints) and fed to every runner. Events before the trajectory 'start'
marker only latch the command and feed the optional static IMU calibration; each runner
starts at the 'start' stamp (t0), which is also where evaluation anchors ground truth.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import yaml

from . import contracts as c
from .core.config import load_runner_configs, parse_overrides
from .core.noise_models import OfflineNoise, offline_grid_id
from .core.runner import EskfRunner

INPUT_TOPICS = ('/cmd_vel', '/imu', '/joint_states', '/odom', '/trajectory/status')
_PRIORITY = {'cmd': 0, 'imu': 1, 'joints': 2}


def _stamp(header) -> float:
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def _yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def mcap_files(bag_dir: Path) -> list[Path]:
    files = sorted(Path(bag_dir).glob('*.mcap'))
    if not files:
        raise FileNotFoundError(f'no .mcap file in {bag_dir}')
    return files


def read_inputs(bag_dir: Path) -> dict:
    """Estimator inputs (no ground truth) as sorted event list + /odom rows + markers."""
    from mcap_ros2.reader import read_ros2_messages

    assert not (set(INPUT_TOPICS) & c.GROUND_TRUTH_TOPICS)
    events, odom, markers = [], [], []
    right, left = None, None
    for path in mcap_files(bag_dir):
        for m in read_ros2_messages(str(path), topics=list(INPUT_TOPICS)):
            topic, msg = m.channel.topic, m.ros_msg
            if topic == '/imu':
                events.append((_stamp(msg.header), _PRIORITY['imu'], 'imu',
                               msg.angular_velocity.z, msg.linear_acceleration.x))
            elif topic == '/joint_states':
                if right is None:
                    names = list(msg.name)
                    right, left = names.index(c.WHEEL_JOINTS[0]), names.index(c.WHEEL_JOINTS[1])
                events.append((_stamp(msg.header), _PRIORITY['joints'], 'joints',
                               msg.velocity[right], msg.velocity[left]))
            elif topic == '/cmd_vel':
                events.append((_stamp(msg.header), _PRIORITY['cmd'], 'cmd',
                               msg.twist.linear.x, msg.twist.angular.z))
            elif topic == '/odom':
                p, tw = msg.pose.pose, msg.twist.twist
                odom.append((_stamp(msg.header), p.position.x, p.position.y, _yaw(p.orientation),
                             tw.linear.x, tw.angular.z))
            elif topic == '/trajectory/status':
                markers.append(json.loads(msg.data))
    events.sort(key=lambda e: (e[0], e[1]))
    odom.sort()
    return {'events': events, 'odom': odom, 'markers': markers}


def marker_time(markers: list[dict], name: str) -> float:
    for mk in markers:
        if mk.get('event') == name:
            return float(mk['t'])
    raise ValueError(f'no {name!r} marker on /trajectory/status')


def run_replay(inputs: dict, cfgs: dict, noise: OfflineNoise) -> dict[str, EskfRunner]:
    t0 = marker_time(inputs['markers'], 'start')
    runners = {cid: EskfRunner(cfg) for cid, cfg in cfgs.items()}
    started = False
    for t, _, kind, a, b in inputs['events']:
        if not started and t >= t0:
            for r in runners.values():
                r.start(t0)
            started = True
        if kind == 'imu':
            g, ax = noise.imu(a, b)
            for r in runners.values():
                r.on_imu(t, g, ax)
        elif kind == 'joints':
            wr, wl = noise.encoders(a, b)
            for r in runners.values():
                r.on_joints(t, wr, wl)
        else:
            for r in runners.values():
                r.on_cmd(t, a, b)
    return runners


def odom_columns(odom_rows: list[tuple]) -> dict[str, np.ndarray]:
    arr = np.asarray(odom_rows, dtype=float).reshape(-1, 6)
    n = len(arr)
    nan = np.full(n, np.nan)
    cols = {'t': arr[:, 0], 'x': arr[:, 1], 'y': arr[:, 2], 'theta': arr[:, 3],
            'v': arr[:, 4], 'omega': arr[:, 5], 'a': nan, 'b_g': nan, 'b_a': nan}
    cols.update({k: nan for k in c.POSE_COV_COLUMNS})
    cols.update({'nis': nan, 'nis_dof': np.zeros(n), 'update_type': np.full(n, 'predict', dtype=object)})
    return cols


def replay_trial(trial_dir: str | Path, enc_std: float = 0.0, imu_noise_scale: float = 1.0,
                 overrides=None, ids=None, config_path=None, tag: str = '',
                 inputs: dict | None = None) -> dict:
    """Replay one trial at one offline noise setting.

    ``tag`` names a variant (e.g. an ablation run with ``overrides``): its output goes to
    est/<grid>_<tag>/. ``inputs`` lets a caller reuse one bag read across several replays.
    """
    import pandas as pd

    trial_dir = Path(trial_dir)
    meta = yaml.safe_load((trial_dir / c.METADATA_FILE).read_text())
    seeds = meta.get('derived_seeds', {})
    ov = {**parse_overrides(overrides),
          'common.noise.enc_std': float(enc_std),
          'common.noise.imu_noise_scale': float(imu_noise_scale)}
    cfgs = load_runner_configs(config_path, overrides=ov, ids=ids)
    any_cfg = next(iter(cfgs.values()))
    noise = OfflineNoise(enc_std, imu_noise_scale,
                         gyro_std_gz=float(any_cfg.noise['gyro_std_gz']),
                         accel_std_gz=float(any_cfg.noise['accel_std_gz']),
                         enc_seed=int(seeds.get('encoder_noise', 0)),
                         imu_seed=int(seeds.get('spare', 1)))

    wall = time.monotonic()
    if inputs is None:
        inputs = read_inputs(trial_dir / c.BAG_DIR)
    runners = run_replay(inputs, cfgs, noise)
    grid = offline_grid_id(enc_std, imu_noise_scale) + (f'_{tag}' if tag else '')
    summary = {'trial_dir': str(trial_dir), 'offline_grid_id': grid, 'tag': tag, 'enc_std': enc_std,
               'imu_noise_scale': imu_noise_scale, 'overrides': {k: v for k, v in ov.items()},
               't_start': marker_time(inputs['markers'], 'start'),
               't_end': marker_time(inputs['markers'], 'end'),
               'n_events': len(inputs['events']), 'configs': {}}
    for cid, r in runners.items():
        out = c.est_path(trial_dir, grid, cid)
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(r.columns(), columns=list(c.EST_COLUMNS)).to_parquet(out, index=False)
        summary['configs'][cid] = {'rows': len(r.rows), 'dropped_late': r.dropped_late}
    out = c.est_path(trial_dir, grid, c.BASELINE_ID)
    pd.DataFrame(odom_columns(inputs['odom']), columns=list(c.EST_COLUMNS)).to_parquet(out, index=False)
    summary['configs'][c.BASELINE_ID] = {'rows': len(inputs['odom'])}
    summary['wall_s'] = round(time.monotonic() - wall, 2)
    (out.parent / 'replay.yaml').write_text(yaml.safe_dump(summary, sort_keys=False))
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description='Replay a trial bag through the ESKF configs.')
    ap.add_argument('trial_dir')
    ap.add_argument('--enc-std', type=float, default=0.0)
    ap.add_argument('--imu-noise-scale', type=float, default=1.0)
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VALUE')
    ap.add_argument('--configs', default='', help='comma-separated subset of config ids')
    ap.add_argument('--config-file', default=None)
    ap.add_argument('--tag', default='', help='variant name; output goes to est/<grid>_<tag>/')
    a = ap.parse_args(argv)
    ids = [s for s in a.configs.split(',') if s] or None
    s = replay_trial(a.trial_dir, a.enc_std, a.imu_noise_scale, a.set, ids, a.config_file, a.tag)
    print(yaml.safe_dump(s, sort_keys=False))


if __name__ == '__main__':
    main()
