"""Statistics helpers and sweep report on synthetic metrics."""
import numpy as np
import pandas as pd
import pytest

from eskf_odom import contracts as c
from eskf_eval.stats import flag_stuck, friedman, holm, median_ci, planned_tests, summary_table


def test_holm_matches_definition():
    adj = holm([0.01, 0.04, 0.03, 0.2])
    # sorted: 0.01*4=0.04, 0.03*3=0.09, 0.04*2=0.08 -> monotone 0.09, 0.2*1 -> 0.2
    assert adj == pytest.approx([0.04, 0.09, 0.09, 0.2])


def test_median_ci_covers_median():
    rng = np.random.default_rng(1)
    x = rng.lognormal(0, 0.3, 40)
    m, lo, hi = median_ci(x)
    assert lo <= m <= hi and hi - lo < 0.5


def _synthetic(n=20, effect=0.5):
    rng = np.random.default_rng(2)
    rows = []
    for i in range(n):
        base = rng.lognormal(np.log(0.02), 0.2)
        for k, cid in enumerate(c.CONFIG_IDS):
            ate = base * (1 + effect * (cid.endswith('_cmd'))) * rng.lognormal(0, 0.05)
            rows.append({'trial': f't{i}', 'config': cid, 'ate_rmse_m': ate,
                         'path_length_m': 4.0, 'nominal_path_m': 4.0})
    return pd.DataFrame(rows)


def test_planned_tests_detect_effect_and_friedman():
    d = _synthetic()
    t = planned_tests(d)
    assert t.loc['enc: cmd vs cv', 'significant (0.05)'] == 'yes'
    assert t.loc['cv: enc+imu vs enc', 'significant (0.05)'] == 'no'
    stat, p, n = friedman(d)
    assert n == 20 and p < 1e-3
    s = summary_table(d, {'ate_rmse_m': 'ATE'})
    assert list(s.index) == list(c.CONFIG_IDS) and '[' in s.loc['enc_cv', 'ATE']


def test_flag_stuck():
    d = pd.DataFrame({'path_length_m': [4.0, 2.0], 'nominal_path_m': [4.0, 4.0]})
    assert flag_stuck(d).tolist() == [False, True]
