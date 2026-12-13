"""Synthetic truth + measurement generator for ESKF tests (no ROS).

Truth is propagated with the *same* discrete process model as the filter plus process noise
sampled from its Qd, and measurements are h(x_true) + N(0, R) with the filter's R. A correct
implementation must therefore be statistically consistent (NEES ~ chi^2).
"""
from __future__ import annotations

import numpy as np

from eskf_odom.core.measurement_models import AccelModel, EncoderModel, GyroModel
from eskf_odom.core.runner import EskfRunner, initial_covariance
from eskf_odom.core.state import N, boxplus


def sample_gaussian(rng: np.random.Generator, cov: np.ndarray) -> np.ndarray:
    lam, vec = np.linalg.eigh(0.5 * (cov + cov.T))
    return vec @ (np.sqrt(np.clip(lam, 0.0, None)) * rng.standard_normal(len(lam)))


def default_command(t: float) -> tuple[float, float]:
    v = 0.2 if t >= 0.5 else 0.0
    w = 0.5 if t >= 2.0 else 0.0
    return v, w


def simulate(cfg, T: float, rng: np.random.Generator, command=default_command,
             checkpoints=(), x_true0: np.ndarray | None = None, noise: bool = True,
             imu_every: int = 1, enc_every: int = 4, cmd_every: int = 4):
    """Run one synthetic trial through an EskfRunner.

    Grid step = cfg.timing.max_dt. Event order at a grid time: cmd, imu, encoders.
    Returns (runner, snapshots) where snapshots[t] = (x_true, x_est, P).
    """
    runner = EskfRunner(cfg)
    dt = float(cfg.timing['max_dt'])
    steps = int(round(T / dt))
    P0 = initial_covariance(cfg.init)
    x0 = np.zeros(N)
    x0[:3] = cfg.init['pose']
    if x_true0 is None:
        x_true = boxplus(x0, sample_gaussian(rng, P0)) if noise else x0.copy()
    else:
        x_true = np.array(x_true0, dtype=float)

    enc = EncoderModel(cfg.robot['wheel_radius'], cfg.robot['wheel_separation'])
    gyro, acc = GyroModel(), AccelModel(cfg.robot.get('imu_lever_arm_x', 0.0))
    s = runner.stds
    nz = (lambda sd, n=1: rng.normal(0.0, sd, n)) if noise else (lambda sd, n=1: np.zeros(n))

    u = np.array(command(0.0), dtype=float)
    runner.on_cmd(0.0, *u)
    runner.start(0.0)
    checkpoints = {int(round(c / dt)) for c in checkpoints}
    snaps = {}
    for k in range(1, steps + 1):
        t = k * dt
        xn, _, Qd = runner.process.step(x_true, u, dt)
        x_true = boxplus(xn, sample_gaussian(rng, Qd)) if noise else xn
        if k % cmd_every == 0:
            u = np.array(command(t), dtype=float)
            runner.on_cmd(t, *u)
        if k % imu_every == 0:
            runner.on_imu(t, float(gyro.h(x_true)[0] + nz(s['gyro'])[0]),
                          float(acc.h(x_true)[0] + nz(s['accel'])[0]))
        if k % enc_every == 0:
            z = enc.h(x_true) + nz(s['encoders'], 2)
            runner.on_joints(t, float(z[0]), float(z[1]))
        if k in checkpoints:
            snaps[round(t, 9)] = (x_true.copy(), runner.filter.x.copy(), runner.filter.P.copy())
    return runner, snaps
