"""Offline noise injection and the replay event loop (no bag needed)."""
import math

import numpy as np
import pytest

from eskf_odom import contracts as c
from eskf_odom.core.config import load_runner_configs
from eskf_odom.core.noise_models import OfflineNoise, offline_grid_id
from eskf_odom.replay_bag import marker_time, odom_columns, run_replay


def test_offline_noise_totals():
    n = OfflineNoise(enc_std=0.05, imu_noise_scale=3.0, gyro_std_gz=2e-4, accel_std_gz=0.017,
                     enc_seed=1, imu_seed=2)
    enc = np.array([n.encoders(0.0, 0.0) for _ in range(20000)])
    imu = np.array([n.imu(0.0, 0.0) for _ in range(20000)])
    assert enc.std(axis=0) == pytest.approx([0.05, 0.05], rel=0.03)
    # added noise: sigma_gz * sqrt(s^2 - 1), so the total with Gazebo's own is s * sigma_gz
    assert imu.std(axis=0) == pytest.approx([2e-4 * math.sqrt(8), 0.017 * math.sqrt(8)], rel=0.03)


def test_offline_noise_common_random_numbers_and_identity():
    a = OfflineNoise(0.01, 2.0, enc_seed=7, imu_seed=8)
    b = OfflineNoise(0.04, 2.0, enc_seed=7, imu_seed=8)
    za, zb = np.array(a.encoders(1.0, 1.0)) - 1.0, np.array(b.encoders(1.0, 1.0)) - 1.0
    assert zb == pytest.approx(4.0 * za)  # same draws, scaled
    z = OfflineNoise(0.0, 1.0)
    assert z.encoders(1.5, -2.0) == (1.5, -2.0) and z.imu(0.3, 0.1) == (0.3, 0.1)
    with pytest.raises(ValueError):
        OfflineNoise(imu_noise_scale=0.5)
    assert offline_grid_id(0.0, 1.0) == 'enc0_imu1' and offline_grid_id(0.05, 4) == 'enc0.05_imu4'


def _straight_events(t_end=4.0, v=0.2, r=0.033):
    ev = []
    for k in range(int(t_end * 200) + 1):
        t = k / 200.0
        moving = t >= 1.0
        if k % 4 == 0:
            ev.append((t, 0, 'cmd', v if moving else 0.0, 0.0))
        ev.append((t, 1, 'imu', 0.0, 0.0))
        if k % 4 == 0:
            w = v / r if moving else 0.0
            ev.append((t, 2, 'joints', w, w))
    return sorted(ev, key=lambda e: (e[0], e[1]))


def test_run_replay_starts_at_marker_and_tracks_straight_line():
    inputs = {'events': _straight_events(), 'markers': [{'event': 'start', 't': 1.0},
                                                        {'event': 'end', 't': 4.0}], 'odom': []}
    cfgs = load_runner_configs(ids=['enc_cv', 'encimu_cmd'])
    runners = run_replay(inputs, cfgs, OfflineNoise())
    for cid, r in runners.items():
        cols = r.columns()
        assert cols['t'][0] >= 1.0 - 1e-9, cid
        assert cols['x'][-1] == pytest.approx(0.2 * 3.0, abs=0.03), cid
        assert abs(cols['y'][-1]) < 1e-3 and r.dropped_late == 0
    assert marker_time(inputs['markers'], 'end') == 4.0
    with pytest.raises(ValueError):
        marker_time([], 'start')


def test_odom_columns_schema():
    cols = odom_columns([(0.0, 1.0, 2.0, 0.1, 0.2, 0.0), (0.02, 1.0, 2.0, 0.1, 0.2, 0.0)])
    assert set(cols) == set(c.EST_COLUMNS)
    assert np.isnan(cols['Pxx']).all() and (cols['nis_dof'] == 0).all()
