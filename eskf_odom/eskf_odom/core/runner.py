"""Drive one ESKF configuration from time-stamped events (cmd, IMU, encoders).

Shared by the live rclpy node and the offline bag replay, so both run identical code.
Events must arrive in non-decreasing stamp order (replay sorts; the live node uses a small
reorder buffer). Late events are dropped and counted.

Timeline:
  * before ``start(t0)``: commands are latched; IMU samples are collected for the optional
    static bias calibration; nothing is estimated.
  * ``start(t0)``: state = configured initial pose, v = omega = a = 0 (robot parked),
    b_g / b_a from the parked-window means if calibration is enabled (else 0); P0 from init
    stds (calibrated biases use std_bg_calibrated / std_ba_calibrated).
  * after start: each event first predicts to its stamp with the zero-order-held command
    (zero after ``cmd_timeout``), then applies its measurement update (if the config uses that
    sensor and the rate limit allows) and records one output row (contracts.EST_COLUMNS).
"""
from __future__ import annotations

import math

import numpy as np

from ..contracts import EST_COLUMNS
from .config import RunnerConfig
from .eskf import ESKF
from .measurement_models import AccelModel, EncoderModel, GyroModel, StackedModel
from .process_models import make_process_model
from .state import A, BA, BG, N, PX, PY, TH, V, W


def measurement_stds(noise: dict) -> dict[str, float]:
    """Filter measurement std per channel.

    Independent error sources add in variance: total^2 = (sensor noise)^2 + extra^2, where the
    sensor noise is what is injected (IMU: scale * gz std; encoders: enc_std) and ``*_extra``
    is the tuned, unmodelled part (quantization, slip, vibration). So R follows the swept
    noise at every level (fairness rule, plan §6b.2) while the tuned part stays fixed.
    """
    s = float(noise['imu_noise_scale'])
    return {
        'gyro': math.hypot(s * float(noise['gyro_std_gz']), float(noise['gyro_std_extra'])),
        'accel': math.hypot(s * float(noise['accel_std_gz']), float(noise['accel_std_extra'])),
        'encoders': math.hypot(float(noise['enc_std']), float(noise['enc_std_extra'])),
    }


def initial_covariance(init: dict) -> np.ndarray:
    sp = [float(v) for v in init['std_pose']]
    std = np.array([sp[0], sp[1], sp[2], init['std_v'], init['std_omega'], init['std_a'],
                    init['std_bg'], init['std_ba']], dtype=float)
    return np.diag(std ** 2)


class EskfRunner:
    def __init__(self, cfg: RunnerConfig):
        self.cfg = cfg
        self.process = make_process_model(cfg.process, cfg.process_params, cfg.noise)
        self.stds = measurement_stds(cfg.noise)
        self.enc_model = EncoderModel(cfg.robot['wheel_radius'], cfg.robot['wheel_separation'])
        imu_models, imu_stds = [], []
        if 'gyro' in cfg.sensors:
            imu_models.append(GyroModel())
            imu_stds.append(self.stds['gyro'])
        if 'accel' in cfg.sensors:
            imu_models.append(AccelModel(cfg.robot.get('imu_lever_arm_x', 0.0)))
            imu_stds.append(self.stds['accel'])
        self.imu_model = StackedModel(imu_models) if imu_models else None
        self.R_imu = np.diag(np.square(imu_stds)) if imu_models else None
        self.use_encoders = 'encoders' in cfg.sensors
        self.R_enc = np.eye(2) * self.stds['encoders'] ** 2

        timing = cfg.timing
        self.max_dt = float(timing['max_dt'])
        self.enc_period = 1.0 / float(timing['enc_rate_hz']) if timing.get('enc_rate_hz') else 0.0
        self.imu_period = 1.0 / float(timing['imu_rate_hz']) if timing.get('imu_rate_hz') else 0.0
        self.cmd_timeout = float(cfg.process_params.get('cmd_timeout', 1.0))

        self.filter: ESKF | None = None
        self.t: float | None = None
        self.u = np.zeros(2)
        self.cmd_t: float | None = None
        self.last_enc_t = -math.inf
        self.last_imu_t = -math.inf
        self.dropped_late = 0
        self._gyro_cal: list[tuple[float, float]] = []   # (t, value) before start
        self._accel_cal: list[tuple[float, float]] = []
        self.calibration: dict = {}
        self.rows: list[tuple] = []

    # ------------------------------------------------------------------ lifecycle
    @property
    def started(self) -> bool:
        return self.filter is not None

    def start(self, t0: float) -> None:
        init = self.cfg.init
        x0 = np.zeros(N)
        x0[PX], x0[PY], x0[TH] = (float(v) for v in init['pose'])
        P0 = initial_covariance(init)
        # Static IMU calibration from the parked pre-start window (identical for every
        # config that uses the sensor; robot parked -> omega = a = 0).
        # Only the last `calibration_window_s` before t0 is used (skips the spawn transient).
        win = float(init.get('calibration_window_s', 2.0))
        gyro = [g for (t, g) in self._gyro_cal if t >= t0 - win]
        accel = [a for (t, a) in self._accel_cal if t >= t0 - win]
        self.calibration = {'n_gyro': len(gyro), 'n_accel': len(accel)}
        if init.get('gyro_bias_calibration') and 'gyro' in self.cfg.sensors and gyro:
            x0[BG] = float(np.mean(gyro))
            P0[BG, BG] = float(init['std_bg_calibrated']) ** 2
        if init.get('accel_bias_calibration') and 'accel' in self.cfg.sensors and accel:
            x0[BA] = float(np.mean(accel))
            P0[BA, BA] = float(init['std_ba_calibrated']) ** 2
        self.filter = ESKF(x0, P0, max_dt=self.max_dt)
        self.t = float(t0)
        self._record('predict', math.nan, 0)

    # ------------------------------------------------------------------ events
    def _late(self, t: float) -> bool:
        if t < self.t:
            self.dropped_late += 1
            return True
        return False

    def on_cmd(self, t: float, v: float, w: float) -> None:
        if self.started:
            if self._late(t):
                return
            self._advance(t)
            self._record('predict', math.nan, 0)
        self.u = np.array([v, w], dtype=float)
        self.cmd_t = float(t)

    def on_imu(self, t: float, gyro_z: float, accel_x: float) -> None:
        if not self.started:
            if self.cfg.init.get('gyro_bias_calibration'):
                self._gyro_cal.append((float(t), float(gyro_z)))
            if self.cfg.init.get('accel_bias_calibration'):
                self._accel_cal.append((float(t), float(accel_x)))
            return
        if self.imu_model is None or self._late(t) or t - self.last_imu_t < self.imu_period - 1e-9:
            return
        self._advance(t)
        self.last_imu_t = t
        z = []
        if 'gyro' in self.cfg.sensors:
            z.append(gyro_z)
        if 'accel' in self.cfg.sensors:
            z.append(accel_x)
        res = self.filter.update(self.imu_model, z, self.R_imu)
        self._record('imu', res.nis, self.imu_model.dim)

    def on_joints(self, t: float, w_right: float, w_left: float) -> None:
        if not self.started or not self.use_encoders or self._late(t):
            return
        if t - self.last_enc_t < self.enc_period - 1e-9:
            return
        self._advance(t)
        self.last_enc_t = t
        res = self.filter.update(self.enc_model, [w_right, w_left], self.R_enc)
        self._record('encoders', res.nis, 2)

    # ------------------------------------------------------------------ internals
    def command(self, t: float) -> np.ndarray:
        """Zero-order-held command valid at time t (zero after the timeout)."""
        if self.cmd_t is None or t - self.cmd_t > self.cmd_timeout:
            return np.zeros(2)
        return self.u

    def _advance(self, t: float) -> None:
        """Predict from self.t to t (caller has already rejected late events)."""
        self.filter.predict(self.process, self.command(self.t), t - self.t)
        self.t = float(t)

    def _record(self, update_type: str, nis: float, dof: int) -> None:
        x, P = self.filter.x, self.filter.P
        self.rows.append((self.t, x[PX], x[PY], x[TH], x[V], x[W], x[A], x[BG], x[BA],
                          P[0, 0], P[0, 1], P[0, 2], P[1, 1], P[1, 2], P[2, 2],
                          nis, dof, update_type))

    def columns(self) -> dict[str, np.ndarray]:
        """Rows as column arrays keyed by contracts.EST_COLUMNS (no pandas needed)."""
        if not self.rows:
            return {c: np.array([]) for c in EST_COLUMNS}
        cols = list(zip(*self.rows))
        out = {c: np.asarray(v, dtype=float) for c, v in zip(EST_COLUMNS[:-1], cols[:-1])}
        out['update_type'] = np.asarray(cols[-1], dtype=object)
        return out
