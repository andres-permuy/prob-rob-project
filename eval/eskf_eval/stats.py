"""Statistics for the main sweep (plan §6).

The unit of analysis is the trial (trajectory × seed); configs are paired within a trial
(same recording). Nothing is averaged over time before testing except the per-trial metric.

  * summaries: median with a 95 % BCa bootstrap CI (resampling whole trials)
  * omnibus:   Friedman test across the six configs (blocks = trials)
  * planned:   7 paired Wilcoxon signed-rank tests on log ATE, Holm-corrected
  * exclusion: a trial is flagged 'stuck' if its true path is < 80 % of the nominal length
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import bootstrap, friedmanchisquare, wilcoxon

from eskf_odom import contracts as c

PLANNED = (
    ('enc: cmd vs cv', 'enc_cmd', 'enc_cv'),
    ('imu: cmd vs cv', 'imu_cmd', 'imu_cv'),
    ('enc+imu: cmd vs cv', 'encimu_cmd', 'encimu_cv'),
    ('cv: enc+imu vs enc', 'encimu_cv', 'enc_cv'),
    ('cv: enc+imu vs imu', 'encimu_cv', 'imu_cv'),
    ('cmd: enc+imu vs enc', 'encimu_cmd', 'enc_cmd'),
    ('cmd: enc+imu vs imu', 'encimu_cmd', 'imu_cmd'),
)
STUCK_PATH_FRACTION = 0.8


def median_ci(x, n_resamples: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return (float(np.median(x)) if len(x) else np.nan, np.nan, np.nan)
    res = bootstrap((x,), np.median, n_resamples=n_resamples, method='BCa',
                    random_state=np.random.default_rng(seed))
    return float(np.median(x)), float(res.confidence_interval.low), float(res.confidence_interval.high)


def holm(pvals: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (monotone)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def flag_stuck(df: pd.DataFrame) -> pd.Series:
    if 'nominal_path_m' not in df:
        return pd.Series(False, index=df.index)
    return df.path_length_m < STUCK_PATH_FRACTION * df.nominal_path_m


def summary_table(d: pd.DataFrame, metrics: dict[str, str]) -> pd.DataFrame:
    """Median [95 % BCa CI] per config for each metric; d = one row per (trial, config)."""
    rows = []
    for cid in [*c.CONFIG_IDS, c.BASELINE_ID]:
        g = d[d.config == cid]
        if g.empty:
            continue
        row = {'config': cid, 'n': int(g.trial.nunique())}
        for col, label in metrics.items():
            if col not in g or g[col].isna().all():
                row[label] = '–'
                continue
            m, lo, hi = median_ci(g[col])
            row[label] = f'{m:.3g} [{lo:.3g}, {hi:.3g}]'
        rows.append(row)
    return pd.DataFrame(rows).set_index('config')


def friedman(d: pd.DataFrame, metric: str = 'ate_rmse_m') -> tuple[float, float, int]:
    piv = d.pivot_table(index='trial', columns='config', values=metric)[list(c.CONFIG_IDS)].dropna()
    stat, p = friedmanchisquare(*[piv[cid] for cid in c.CONFIG_IDS])
    return float(stat), float(p), len(piv)


def planned_tests(d: pd.DataFrame, metric: str = 'ate_rmse_m') -> pd.DataFrame:
    piv = d.pivot_table(index='trial', columns='config', values=metric)
    rows, ps = [], []
    for label, a, b in PLANNED:
        r = np.log2(piv[a] / piv[b]).dropna()
        p = float(wilcoxon(r).pvalue) if len(r) >= 6 and np.any(r != 0) else np.nan
        ps.append(p)
        med, lo, hi = median_ci(r)
        rows.append({'comparison': label, 'n': len(r),
                     'median ratio A/B [95% CI]': f'{2 ** med:.3g} [{2 ** lo:.3g}, {2 ** hi:.3g}]',
                     'A better in': f'{100 * (r < 0).mean():.0f} %', 'p': p})
    out = pd.DataFrame(rows).set_index('comparison')
    out['p (Holm)'] = holm(ps)
    out['significant (0.05)'] = np.where(out['p (Holm)'] < 0.05, 'yes', 'no')
    return out
