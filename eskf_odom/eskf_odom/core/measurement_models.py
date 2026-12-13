"""Measurement models h(x) and their error-state Jacobians H.

All models are functions of Euclidean sub-states only (no heading), so the error-state
Jacobian equals the nominal-state Jacobian: H_dx = H_x * d(x (+) dx)/d(dx) = H_x * I.
"""
from __future__ import annotations

import numpy as np

from .state import A, BA, BG, N, V, W


class MeasurementModel:
    name = 'base'
    dim = 0

    def h(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def H(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class EncoderModel(MeasurementModel):
    """Wheel angular velocities [omega_right, omega_left] (rad/s), order as contracts.WHEEL_JOINTS."""
    name = 'encoders'
    dim = 2

    def __init__(self, wheel_radius: float, wheel_separation: float):
        self.r = float(wheel_radius)
        self.half = float(wheel_separation) / 2.0
        self._H = np.zeros((2, N))
        self._H[0, V], self._H[0, W] = 1.0 / self.r, self.half / self.r
        self._H[1, V], self._H[1, W] = 1.0 / self.r, -self.half / self.r

    def h(self, x):
        return np.array([(x[V] + self.half * x[W]) / self.r, (x[V] - self.half * x[W]) / self.r])

    def H(self, x):
        return self._H.copy()


class GyroModel(MeasurementModel):
    """Gyro z: omega + b_g."""
    name = 'gyro'
    dim = 1

    def h(self, x):
        return np.array([x[W] + x[BG]])

    def H(self, x):
        H = np.zeros((1, N))
        H[0, W] = H[0, BG] = 1.0
        return H


class AccelModel(MeasurementModel):
    """Accel x (body forward): a + b_a - lever_x * omega^2 (lever arm is 0 in sim, Phase 0 #5b).

    Gravity leakage from the resting pitch (+0.055 m/s^2, Phase 0 #5c) is absorbed by b_a.
    """
    name = 'accel'
    dim = 1

    def __init__(self, lever_x: float = 0.0):
        self.lever_x = float(lever_x)

    def h(self, x):
        return np.array([x[A] + x[BA] - self.lever_x * x[W] ** 2])

    def H(self, x):
        H = np.zeros((1, N))
        H[0, A] = H[0, BA] = 1.0
        H[0, W] = -2.0 * self.lever_x * x[W]
        return H


class StackedModel(MeasurementModel):
    """Several models fused as one update (block-diagonal noise)."""

    def __init__(self, models):
        self.models = tuple(models)
        self.name = '+'.join(m.name for m in self.models)
        self.dim = sum(m.dim for m in self.models)

    def h(self, x):
        return np.concatenate([m.h(x) for m in self.models])

    def H(self, x):
        return np.vstack([m.H(x) for m in self.models])
