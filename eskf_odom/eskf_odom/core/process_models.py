"""Process (prediction) models for the 2D ESKF.

Each model implements ``step(x, u, dt) -> (x_next, F, Qd)``:
  x_next  nominal state after dt,
  F       error-state transition Jacobian d(x_next (-) .)/d(dx) evaluated at x,
  Qd      discrete process-noise covariance added to the error state.

Pose integration (shared, midpoint heading):
    theta_m = theta + omega*dt/2
    p      += v*dt*[cos theta_m, sin theta_m]
    theta  += omega*dt
The velocity states use the values at the *start* of the step.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np

from .state import A, BA, BG, N, PX, PY, TH, V, W, wrap


def _pose_step(x: np.ndarray, dt: float, xn: np.ndarray, F: np.ndarray) -> None:
    th, v, w = x[TH], x[V], x[W]
    thm = th + 0.5 * w * dt
    c, s = math.cos(thm), math.sin(thm)
    xn[PX] = x[PX] + v * dt * c
    xn[PY] = x[PY] + v * dt * s
    xn[TH] = wrap(th + w * dt)
    F[PX, TH] = -v * dt * s
    F[PX, V] = dt * c
    F[PX, W] = -0.5 * v * dt * dt * s
    F[PY, TH] = v * dt * c
    F[PY, V] = dt * s
    F[PY, W] = 0.5 * v * dt * dt * c
    F[TH, W] = dt


class ProcessModel(ABC):
    name: str = 'base'
    uses_command: bool = False

    @abstractmethod
    def step(self, x: np.ndarray, u: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ...

    def propagate(self, x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
        return self.step(x, u, dt)[0]


class ConstantVelocityModel(ProcessModel):
    """Constant turn rate / constant acceleration; omega, a and both biases are random walks.

    Continuous white-noise intensities: q_omega [rad^2/s^3], q_a [m^2/s^5], q_v [m^2/s^3],
    bias random walks bg_rw [rad/s/sqrt(s)], ba_rw [m/s^2/sqrt(s)]. Commands are ignored.
    """
    name = 'cv'

    def __init__(self, q_omega: float, q_a: float, q_v: float = 0.0,
                 bg_rw: float = 0.0, ba_rw: float = 0.0):
        self.qc = np.zeros(N)
        self.qc[V], self.qc[W], self.qc[A] = q_v, q_omega, q_a
        self.qc[BG], self.qc[BA] = bg_rw ** 2, ba_rw ** 2

    def step(self, x, u, dt):
        xn = np.array(x, dtype=float)
        F = np.eye(N)
        _pose_step(x, dt, xn, F)
        xn[V] = x[V] + x[A] * dt
        F[V, A] = dt
        return xn, F, np.diag(self.qc * dt)


class CmdModel(ProcessModel):
    """/cmd_vel-driven model (Lab 4, corrected in Phase 0 - docs/phase0_findings.md #7).

    Linear: acceleration-limited tracker. The small-error part is a fast first-order lag
    (90 % time tau_v_track, Lab 4 convention alpha = 0.1**(dt/tau)), saturated at a_max:
        d   = (1 - alpha_v) * (G_v*u_v - v)
        v'  = v + clip(d, -a_max*dt, +a_max*dt)
        a'  = (v' - v) / dt                      (a is slaved to the ramp)
    Angular: Lab 4 first-order lag  omega' = alpha_w*omega + G_w*(1 - alpha_w)*u_w.
    Input noise Sigma_u (Lab 4 zero-command std) enters through dx'/du; q_v, q_omega, q_a
    add model-mismatch noise; biases are random walks.
    """
    name = 'cmd'
    uses_command = True

    def __init__(self, G_v: float, a_max: float | None, tau_v_track: float, G_w: float,
                 tau_w: float, sigma_u, q_v: float = 0.0, q_omega: float = 0.0, q_a: float = 0.0,
                 bg_rw: float = 0.0, ba_rw: float = 0.0):
        self.G_v, self.a_max, self.tau_v = G_v, a_max, tau_v_track
        self.G_w, self.tau_w = G_w, tau_w
        self.Sigma_u = np.diag(np.square(np.asarray(sigma_u, dtype=float)))
        self.qc = np.zeros(N)
        self.qc[V], self.qc[W], self.qc[A] = q_v, q_omega, q_a
        self.qc[BG], self.qc[BA] = bg_rw ** 2, ba_rw ** 2

    def step(self, x, u, dt):
        u_v, u_w = float(u[0]), float(u[1])
        xn = np.array(x, dtype=float)
        F = np.eye(N)
        Lu = np.zeros((N, 2))
        _pose_step(x, dt, xn, F)

        # linear: saturated tracker
        alpha_v = 0.1 ** (dt / self.tau_v)
        d = (1.0 - alpha_v) * (self.G_v * u_v - x[V])
        lim = math.inf if self.a_max is None else self.a_max * dt
        F[A, A] = 0.0
        if abs(d) < lim:
            xn[V] = x[V] + d
            xn[A] = d / dt
            F[V, V] = alpha_v
            F[A, V] = -(1.0 - alpha_v) / dt
            Lu[V, 0] = self.G_v * (1.0 - alpha_v)
            Lu[A, 0] = self.G_v * (1.0 - alpha_v) / dt
        else:
            step_v = math.copysign(lim, d)
            xn[V] = x[V] + step_v
            xn[A] = step_v / dt
            # F[V, V] = 1 (identity), F[A, V] = 0: saturated ramp does not depend on v

        # angular: Lab 4 lag
        alpha_w = 0.1 ** (dt / self.tau_w)
        xn[W] = alpha_w * x[W] + self.G_w * (1.0 - alpha_w) * u_w
        F[W, W] = alpha_w
        Lu[W, 1] = self.G_w * (1.0 - alpha_w)

        Qd = Lu @ self.Sigma_u @ Lu.T + np.diag(self.qc * dt)
        return xn, F, Qd


def make_process_model(kind: str, params: dict, noise: dict) -> ProcessModel:
    """Build a process model from the YAML 'process.<kind>' block and 'noise' block."""
    bias = dict(bg_rw=float(noise['bg_random_walk']), ba_rw=float(noise['ba_random_walk']))
    if kind == 'cv':
        return ConstantVelocityModel(q_omega=float(params['q_omega']), q_a=float(params['q_a']),
                                     q_v=float(params.get('q_v', 0.0)), **bias)
    if kind == 'cmd':
        a_max = params.get('a_max')
        return CmdModel(G_v=float(params['G_v']), a_max=None if a_max is None else float(a_max),
                        tau_v_track=float(params['tau_v_track']), G_w=float(params['G_w']),
                        tau_w=float(params['tau_w']), sigma_u=params['sigma_u'],
                        q_v=float(params.get('q_v', 0.0)), q_omega=float(params.get('q_omega', 0.0)),
                        q_a=float(params.get('q_a', 0.0)), **bias)
    raise ValueError(f'unknown process model {kind!r}')
