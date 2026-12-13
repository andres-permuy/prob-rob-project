"""Alignment, metrics and plotting on synthetic data (no bag needed)."""
import numpy as np
import pandas as pd
import pytest

from eskf_odom import contracts as c
from eskf_eval.align import align, anchor, gt_valid_mask
from eskf_eval.metrics import NEES_BAND, path_length, pose_nees, trial_metrics
from eskf_eval.se2 import interp_pose, to_frame, wrap


def _circle(t, x0=2.0, y0=-1.0, th0=0.7, R=1.0, w=0.3):
    """Arc in a world frame that does not start at the origin."""
    th = th0 + w * t
    x = x0 + R * (np.sin(th) - np.sin(th0))
    y = y0 - R * (np.cos(th) - np.cos(th0))
    return pd.DataFrame({'t': t, 'x': x, 'y': y, 'theta': wrap(th)})


def _est_from(gt_a, sig=(0.01, 0.02, 0.005)):
    est = gt_a.copy()
    for col in c.POSE_COV_COLUMNS:
        est[col] = 0.0
    est['Pxx'], est['Pyy'], est['Ptt'] = sig[0] ** 2, sig[1] ** 2, sig[2] ** 2
    return est


def test_wrap_and_heading_interp_across_pi():
    assert wrap(np.pi) == pytest.approx(-np.pi) and wrap(3 * np.pi / 2) == pytest.approx(-np.pi / 2)
    _, _, th = interp_pose(0.5, [0.0, 1.0], [0, 0], [0, 0], [np.pi - 0.1, -np.pi + 0.1])
    assert abs(wrap(th - np.pi)) == pytest.approx(0.0, abs=1e-12)


def test_anchor_puts_start_pose_at_origin():
    gt = _circle(np.arange(0, 20, 0.01))
    a = anchor(gt, 5.0)
    x, y, th = interp_pose(5.0, a.t, a.x, a.y, a.theta)
    assert (x, y, th) == pytest.approx((0, 0, 0), abs=1e-6)
    # rigid transform: distances preserved
    assert path_length(a, 0, 20) == pytest.approx(path_length(gt, 0, 20))
    x2, y2, _ = to_frame(1.0, 0.0, 0.0, 0.0, 0.0, np.pi / 2)
    assert (x2, y2) == pytest.approx((0.0, -1.0))


def test_perfect_estimate_gives_zero_error_and_odom_reanchor():
    gt = _circle(np.arange(0, 20, 0.01))
    gt_a = anchor(gt, 2.0)
    est = _est_from(gt_a[gt_a.t >= 2.0].iloc[::3])
    al = align(est, gt_a, 2.0, 18.0)
    assert al.gt_valid.all() and np.abs(al[['ex', 'ey', 'eth']].to_numpy()).max() < 1e-4
    # /odom in its own (spawn) frame: re-anchoring at t0 recovers the same result
    odom = _est_from(gt.iloc[::2].reset_index(drop=True))
    al_o = align(odom, gt_a, 2.0, 18.0, reanchor=True)
    assert np.abs(al_o[['ex', 'ey', 'eth']].to_numpy()).max() < 1e-4
    assert al.t.min() >= 2.0 and al.t.max() <= 18.0


def test_gt_gap_flags_invalid():
    t_gt = np.r_[np.arange(0, 1, 0.01), np.arange(1.5, 3, 0.01)]
    ok = gt_valid_mask(np.array([0.5, 1.2, 2.0, 5.0]), t_gt)
    assert ok.tolist() == [True, False, True, False]


def test_metrics_known_offsets_and_nees():
    gt = _circle(np.arange(0, 10, 0.01), x0=0, y0=0, th0=0)
    gt_a = anchor(gt, 0.0)
    est = _est_from(gt_a, sig=(0.01, 0.01, 0.01))
    est['x'] += 0.03  # constant 3 cm x error = 3 sigma
    al = align(est, gt_a, 0.0, 9.99)
    m = trial_metrics(al, gt_a, 0.0, 9.99)
    assert m['ate_rmse_m'] == pytest.approx(0.03, rel=1e-3)
    assert m['final_err_m'] == pytest.approx(0.03, rel=1e-3)
    assert m['anees'] == pytest.approx(9.0, rel=1e-3)
    assert m['pct_nees_in_band'] == pytest.approx(100.0)  # 9.0 < 9.348
    assert m['heading_rmse_deg'] == pytest.approx(0.0, abs=1e-6)
    assert m['path_length_m'] == pytest.approx(0.3 * 9.99, rel=1e-3)
    assert NEES_BAND == pytest.approx((0.2158, 9.3484), abs=1e-3)


def test_pose_nees_statistics_and_missing_cov():
    rng = np.random.default_rng(0)
    n = 20000
    P = np.array([[4e-4, 1e-4, 0], [1e-4, 2e-4, 0], [0, 0, 1e-4]])
    e = rng.multivariate_normal(np.zeros(3), P, n)
    df = pd.DataFrame({'ex': e[:, 0], 'ey': e[:, 1], 'eth': e[:, 2]})
    for k, v in zip(c.POSE_COV_COLUMNS, (P[0, 0], P[0, 1], P[0, 2], P[1, 1], P[1, 2], P[2, 2])):
        df[k] = v
    assert pose_nees(df).mean() == pytest.approx(3.0, rel=0.03)
    df['Pxx'] = np.nan
    assert np.isnan(pose_nees(df)).all()


def test_plots_render(tmp_path):
    from eskf_eval.plots import fig_errors, fig_trajectories
    gt = _circle(np.arange(0, 10, 0.02), x0=0, y0=0, th0=0)
    gt_a = anchor(gt, 0.0)
    aligned = {}
    for i, cid in enumerate(c.CONFIG_IDS):
        est = _est_from(gt_a)
        est['x'] += 0.005 * i * est.t
        aligned[cid] = align(est, gt_a, 0.0, 9.9)
    f1 = fig_trajectories(aligned, gt_a, 'synthetic', tmp_path / 'F1.png')
    f2 = fig_errors(aligned, 'synthetic', tmp_path / 'F2.png')
    assert f1.stat().st_size > 10_000 and f2.stat().st_size > 10_000
