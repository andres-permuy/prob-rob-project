"""Sweep YAML parsing and the trial-name/hash contract shared with trial_launch."""
from pathlib import Path

import pytest

from eskf_odom import contracts as c
from eskf_sim.sweep_spec import (Sweep, estimate_wall_s, load_sweep, parse_sweep, parse_slip,
                                 trial_params)

DOC = {
    'name': 't', 'output_root': '/tmp/x', 'trajectories': ['square_1m', 'figure8'],
    'seeds': {'base': 10, 'count': 3},
    'grid': {'wheel_slip': ['none', 0.12], 'cmd_noise': [0.01]},
    'points': [{'wheel_slip': 0.12, 'cmd_noise': 0.03}, {'wheel_slip': 0.12, 'cmd_noise': 0.01}],
    'offline_grid': [{'enc_std': 0.05}],
}


def test_expansion_and_dedup():
    sw = parse_sweep(DOC)
    # 2 trajectories x (2 grid + 1 new point; the duplicate point is dropped) x 3 seeds
    assert len(sw.trials) == 2 * 3 * 3
    assert len({t.name for t in sw.trials}) == len(sw.trials)
    assert sw.offline_grid == [{'enc_std': 0.05, 'imu_noise_scale': 1.0}]
    assert sw.sweep_dir == Path('/tmp/x/t')
    assert {t.seed for t in sw.trials} == {10, 11, 12}


def test_trial_params_match_launch_contract():
    p = trial_params('none', 0.01)
    assert p == {'wheel_slip': 0.0, 'cmd_noise': 0.01, 'sensor_noise_scale': 1.0, 'rtf': 3.0,
                 'engine': 'dart', 'wheel_slip_enabled': False}
    assert parse_slip('None') is None and parse_slip(0.5) == 0.5
    t = parse_sweep(DOC).trials[0]
    assert t.name == c.trial_dir_name(t.trajectory, t.params, t.seed)
    assert t.name.endswith(t.param_hash)
    args = t.launch_args(Path('/o'))
    assert 'wheel_slip:=none' in args and 'out_dir:=/o' in args


def test_unknown_keys_rejected():
    with pytest.raises(KeyError):
        parse_sweep({**DOC, 'gird': {}})
    with pytest.raises(KeyError):
        parse_sweep({**DOC, 'points': [{'slip': 0.1}]})


def test_library_sweeps_parse_and_estimate():
    for name in ('smoke', 'tuning', 'pilot'):
        sw = load_sweep(name)
        assert isinstance(sw, Sweep) and sw.trials
        est = estimate_wall_s(sw, {t: 60.0 for t in {s.trajectory for s in sw.trials}})
        assert est > 0
    pilot = load_sweep('pilot')
    assert len(pilot.trials) == 3 * 7 * 5
    assert set(load_sweep('tuning').trials[0].__dict__) and all(
        t.seed >= 9000 for t in load_sweep('tuning').trials)
