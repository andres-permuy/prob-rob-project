"""Per-trial, per-config metrics (plan §6.2).

Accuracy: ATE RMSE (anchored, no best-fit alignment), final position error and drift as % of
ground-truth path length, heading RMSE and final heading error.
Consistency: pose NEES (3 dof) mean and % inside the two-sided 95% chi^2_3 band; % of samples
inside +-3 sigma per axis; normalised innovation (sum NIS / sum dof) per update type.
Samples are the estimate's posterior stamps inside the window where ground truth is valid.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2

from eskf_odom import contracts as c

NEES_DOF = 3
NEES_BAND = tuple(float(v) for v in chi2.ppf([0.025, 0.975], NEES_DOF))  # (0.216, 9.348)


def path_length(gt: pd.DataFrame, t_start: float, t_end: float) -> float:
    g = gt[(gt.t >= t_start) & (gt.t <= t_end)]
    return float(np.sum(np.hypot(np.diff(g.x), np.diff(g.y))))


def pose_nees(al: pd.DataFrame) -> np.ndarray:
    """e^T P^-1 e per row; NaN where the covariance is missing or singular."""
    P = np.empty((len(al), 3, 3))
    xx, xy, xt, yy, yt, tt = (al[k].to_numpy(dtype=float) for k in c.POSE_COV_COLUMNS)
    P[:, 0, 0], P[:, 0, 1], P[:, 0, 2] = xx, xy, xt
    P[:, 1, 0], P[:, 1, 1], P[:, 1, 2] = xy, yy, yt
    P[:, 2, 0], P[:, 2, 1], P[:, 2, 2] = xt, yt, tt
    e = al[['ex', 'ey', 'eth']].to_numpy(dtype=float)
    out = np.full(len(al), np.nan)
    ok = np.isfinite(P).all(axis=(1, 2))
    if ok.any():
        with np.errstate(all='ignore'):
            sol = np.linalg.solve(P[ok], e[ok][..., None])[..., 0]
        out[ok] = np.einsum('ij,ij->i', e[ok], sol)
    return out


def nis_by_type(est: pd.DataFrame, t_start: float, t_end: float) -> dict[str, float]:
    w = est[(est.t >= t_start) & (est.t <= t_end) & (est.nis_dof > 0)]
    out = {}
    for ut, g in w.groupby('update_type'):
        out[f'nis_per_dof_{ut}'] = float(g.nis.sum() / g.nis_dof.sum())
        out[f'n_updates_{ut}'] = int(len(g))
    return out


def trial_metrics(al: pd.DataFrame, gt: pd.DataFrame, t_start: float, t_end: float,
                  est: pd.DataFrame | None = None) -> dict[str, float]:
    v = al[al.gt_valid]
    if v.empty:
        raise ValueError('no valid samples in the evaluation window')
    pos2 = v.ex ** 2 + v.ey ** 2
    last = v.iloc[-1]
    L = path_length(gt, t_start, t_end)
    final_err = float(np.hypot(last.ex, last.ey))
    m = {
        'n_samples': int(len(v)),
        'frac_gt_valid': float(al.gt_valid.mean()),
        'path_length_m': L,
        'ate_rmse_m': float(np.sqrt(pos2.mean())),
        'final_err_m': final_err,
        'final_drift_pct': 100.0 * final_err / L if L > 0 else np.nan,
        'max_err_m': float(np.sqrt(pos2.max())),
        'heading_rmse_deg': float(np.degrees(np.sqrt((v.eth ** 2).mean()))),
        'final_heading_err_deg': float(np.degrees(last.eth)),
    }
    nees = pose_nees(v)
    has_cov = np.isfinite(nees)
    if has_cov.any():
        nz = nees[has_cov]
        m['anees'] = float(nz.mean())
        m['nees_median'] = float(np.median(nz))
        m['pct_nees_in_band'] = float(100.0 * np.mean((nz >= NEES_BAND[0]) & (nz <= NEES_BAND[1])))
        vv = v[has_cov]
        inside = []
        for e_col, p_col, tag in (('ex', 'Pxx', 'x'), ('ey', 'Pyy', 'y'), ('eth', 'Ptt', 'theta')):
            ins = np.abs(vv[e_col]) <= 3.0 * np.sqrt(vv[p_col])
            m[f'pct_in_3sigma_{tag}'] = float(100.0 * ins.mean())
            inside.append(ins.to_numpy())
        m['pct_in_3sigma_all'] = float(100.0 * np.mean(np.logical_and.reduce(inside)))
        m['final_sigma_pos_m'] = float(np.sqrt(last.Pxx + last.Pyy))
    if est is not None and 'nis_dof' in est and (est.nis_dof > 0).any():
        m.update(nis_by_type(est, t_start, t_end))
    return m
