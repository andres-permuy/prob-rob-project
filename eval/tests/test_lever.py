"""eval/scripts/lever_arm.py: the lever-arm fit recovers a known offset and removing it zeroes it."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location(
    'lever_arm', Path(__file__).resolve().parents[1] / 'scripts' / 'lever_arm.py')
lever = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lever)


def _synthetic(d, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    th = np.cumsum(np.full(2000, 0.005)) + 0.3            # turning, heading 0.3 .. 10.3 rad
    th0 = th[0]
    ex = (np.cos(th) - np.cos(th0)) * d[0] - (np.sin(th) - np.sin(th0)) * d[1]
    ey = (np.sin(th) - np.sin(th0)) * d[0] + (np.cos(th) - np.cos(th0)) * d[1]
    return pd.DataFrame({'gtheta': th, 'ex': ex + noise * rng.standard_normal(len(th)),
                         'ey': ey + noise * rng.standard_normal(len(th))})


def test_fit_recovers_offset():
    d = np.array([-0.0025, -0.011])
    est = lever.fit_d(_synthetic(d, noise=1e-3))
    assert np.allclose(est, d, atol=3e-4)


def test_remove_lever_zeroes_pure_offset():
    d = np.array([0.004, -0.009])
    cor = lever.remove_lever(_synthetic(d), d)
    assert np.abs(cor.ex).max() < 1e-12 and np.abs(cor.ey).max() < 1e-12


def test_zero_heading_change_has_no_lever_error():
    al = _synthetic(np.array([0.01, 0.01]))
    assert al.ex.iloc[0] == 0 and al.ey.iloc[0] == 0
