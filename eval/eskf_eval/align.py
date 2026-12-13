"""Put an estimate and ground truth on the same stamps and in the same frame.

Anchoring (plan §6.1): the filter starts at the zero pose at t0 = 'start' marker, so ground
truth is expressed in the frame of its own pose at t0. The /odom baseline started at spawn,
so it is re-anchored the same way (its pose at t0 becomes the origin). No other alignment
(no Umeyama / best-fit rotation): heading errors must count.

Errors are evaluated at the estimate's own stamps (last row per stamp = the posterior), with
ground truth interpolated there; a sample is invalid if the bracketing GT samples are more
than ``max_gt_gap`` apart.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from eskf_odom import contracts as c

from .se2 import interp_pose, to_frame, wrap

MAX_GT_GAP = 0.1


def anchor(df: pd.DataFrame, t0: float) -> pd.DataFrame:
    """Copy of a pose table (t, x, y, theta) expressed in its own pose at t0."""
    x0, y0, th0 = (float(v) for v in interp_pose(t0, df.t, df.x, df.y, df.theta))
    out = df.copy()
    out['x'], out['y'], out['theta'] = to_frame(df.x, df.y, df.theta, x0, y0, th0)
    return out


def gt_valid_mask(t_query: np.ndarray, t_gt: np.ndarray, max_gap: float = MAX_GT_GAP) -> np.ndarray:
    i = np.searchsorted(t_gt, t_query, side='right')
    inside = (i > 0) & (i < len(t_gt))
    ok = np.zeros(len(t_query), dtype=bool)
    ii = i[inside]
    ok[inside] = (t_gt[ii] - t_gt[ii - 1]) <= max_gap
    exact = np.isin(t_query, t_gt)  # a query exactly on the last GT sample is fine
    return ok | exact


def align(est: pd.DataFrame, gt_anchored: pd.DataFrame, t_start: float, t_end: float,
          reanchor: bool = False, max_gt_gap: float = MAX_GT_GAP) -> pd.DataFrame:
    """Error table on the estimate's stamps within [t_start, t_end].

    Columns: t, x, y, theta (estimate), gx, gy, gtheta (truth), ex, ey, eth (est - truth,
    eth wrapped), the six pose-covariance columns, and gt_valid.
    """
    e = est.drop_duplicates('t', keep='last').sort_values('t')
    if reanchor:
        e = anchor(e, t_start)
    e = e[(e.t >= t_start - 1e-9) & (e.t <= t_end + 1e-9)].reset_index(drop=True)
    t = e.t.to_numpy()
    gx, gy, gth = interp_pose(t, gt_anchored.t.to_numpy(), gt_anchored.x.to_numpy(),
                              gt_anchored.y.to_numpy(), gt_anchored.theta.to_numpy())
    out = pd.DataFrame({'t': t, 'x': e.x.to_numpy(), 'y': e.y.to_numpy(),
                        'theta': e.theta.to_numpy(), 'gx': gx, 'gy': gy, 'gtheta': gth})
    out['ex'] = out.x - gx
    out['ey'] = out.y - gy
    out['eth'] = wrap(out.theta - gth)
    for col in c.POSE_COV_COLUMNS:
        out[col] = e[col].to_numpy(dtype=float)
    out['gt_valid'] = gt_valid_mask(t, gt_anchored.t.to_numpy(), max_gt_gap)
    return out
