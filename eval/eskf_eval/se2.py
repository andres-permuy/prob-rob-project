"""Planar pose helpers (vectorised over numpy arrays)."""
from __future__ import annotations

import numpy as np


def wrap(a):
    """Wrap angle(s) to [-pi, pi)."""
    return (np.asarray(a, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi


def yaw_from_quat(x, y, z, w):
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def to_frame(x, y, theta, x0: float, y0: float, theta0: float):
    """Express world poses in the frame of pose (x0, y0, theta0): T0^-1 * T."""
    c, s = np.cos(theta0), np.sin(theta0)
    dx, dy = np.asarray(x) - x0, np.asarray(y) - y0
    return c * dx + s * dy, -s * dx + c * dy, wrap(np.asarray(theta) - theta0)


def interp_pose(t_query, t, x, y, theta):
    """Linear interpolation of x, y and (unwrapped) heading at t_query."""
    th_u = np.unwrap(np.asarray(theta, dtype=float))
    return (np.interp(t_query, t, x), np.interp(t_query, t, y),
            wrap(np.interp(t_query, t, th_u)))
