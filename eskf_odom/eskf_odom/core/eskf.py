"""Error-state Kalman filter: predict, correct, inject, reset (2D)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .measurement_models import MeasurementModel
from .process_models import ProcessModel
from .state import N, POSE, boxplus, symmetrize


@dataclass
class UpdateResult:
    nu: np.ndarray      # innovation z - h(x)
    S: np.ndarray       # innovation covariance
    nis: float          # nu^T S^-1 nu  (chi^2 with dim(nu) dof if consistent)
    dx: np.ndarray      # injected error-state estimate


class ESKF:
    """Nominal state ``x`` (8) + error-state covariance ``P`` (8x8)."""

    def __init__(self, x0: np.ndarray, P0: np.ndarray, max_dt: float = 0.005):
        self.x = np.array(x0, dtype=float)
        self.P = symmetrize(np.array(P0, dtype=float))
        if self.x.shape != (N,) or self.P.shape != (N, N):
            raise ValueError('state must be (8,), covariance (8, 8)')
        self.max_dt = float(max_dt)

    # ------------------------------------------------------------------ predict
    def predict(self, model: ProcessModel, u, dt: float) -> None:
        """Propagate nominal state and error covariance by dt (sub-stepped to <= max_dt)."""
        if dt <= 0.0:
            return
        n = max(1, math.ceil(dt / self.max_dt - 1e-9))
        h = dt / n
        u = np.asarray(u, dtype=float)
        for _ in range(n):
            xn, F, Qd = model.step(self.x, u, h)
            self.P = F @ self.P @ F.T + Qd
            self.x = xn
        self.P = symmetrize(self.P)

    # ------------------------------------------------------------------ correct
    def update(self, model: MeasurementModel, z, R) -> UpdateResult:
        z = np.atleast_1d(np.asarray(z, dtype=float))
        return self.update_linearized(model.H(self.x), z - model.h(self.x), np.atleast_2d(R))

    def update_linearized(self, H: np.ndarray, nu: np.ndarray, R: np.ndarray) -> UpdateResult:
        P = self.P
        PHt = P @ H.T
        S = symmetrize(H @ PHt + R)
        K = np.linalg.solve(S, PHt.T).T          # K = P H^T S^-1  (S symmetric)
        dx = K @ nu
        I_KH = np.eye(N) - K @ H
        self.P = symmetrize(I_KH @ P @ I_KH.T + K @ R @ K.T)   # Joseph form
        self._inject(dx)
        self._reset(dx)
        nis = float(nu @ np.linalg.solve(S, nu))
        return UpdateResult(nu=nu, S=S, nis=nis, dx=dx)

    # ------------------------------------------------------------------ inject / reset
    def _inject(self, dx: np.ndarray) -> None:
        """x <- x (+) dx."""
        self.x = boxplus(self.x, dx)

    @staticmethod
    def reset_jacobian(dx: np.ndarray) -> np.ndarray:
        """G = d(dx_new)/d(dx) at the reset.

        In 3D, G = blkdiag(I, I - [dtheta/2]x, I). SO(2) is abelian (its adjoint is 1),
        so the heading block is exactly 1 and G = I: the reset leaves P unchanged.
        Kept explicit so the ESKF structure is visible and tested.
        """
        return np.eye(N)

    def _reset(self, dx: np.ndarray) -> None:
        """Error state mean returns to zero; covariance transformed by G."""
        G = self.reset_jacobian(dx)
        self.P = symmetrize(G @ self.P @ G.T)

    # ------------------------------------------------------------------ accessors
    def pose_cov(self) -> np.ndarray:
        return self.P[POSE, POSE].copy()
