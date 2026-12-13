"""State layout and manifold helpers for the 2D ESKF.

Nominal state x (8):  [p_x, p_y, theta, v, omega, a, b_g, b_a]
Error state dx (8):   [dp_x, dp_y, dtheta, dv, domega, da, db_g, db_a]

All error components are additive. The heading error lives in the tangent space of SO(2),
which is 1-D and commutative, so x (+) dx = x + dx with theta re-wrapped, and the local and
global heading errors are identical. Position error is in the world (odom) frame, which is
what the evaluation's NEES uses directly (contracts: additive world-frame error).
"""
from __future__ import annotations

import math

import numpy as np

PX, PY, TH, V, W, A, BG, BA = range(8)
N = 8
STATE_NAMES = ('x', 'y', 'theta', 'v', 'omega', 'a', 'b_g', 'b_a')
POSE = slice(0, 3)


def wrap(angle: float) -> float:
    """Wrap an angle to [-pi, pi]."""
    return math.remainder(angle, 2.0 * math.pi)


def boxplus(x: np.ndarray, dx: np.ndarray) -> np.ndarray:
    """x (+) dx: inject an error-state correction into the nominal state."""
    y = np.asarray(x, dtype=float) + np.asarray(dx, dtype=float)
    y[TH] = wrap(y[TH])
    return y


def boxminus(x1: np.ndarray, x0: np.ndarray) -> np.ndarray:
    """x1 (-) x0: error state that takes x0 to x1 (heading difference wrapped)."""
    d = np.asarray(x1, dtype=float) - np.asarray(x0, dtype=float)
    d[TH] = wrap(d[TH])
    return d


def symmetrize(P: np.ndarray) -> np.ndarray:
    return 0.5 * (P + P.T)
