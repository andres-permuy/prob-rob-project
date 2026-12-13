"""Seeded offline sensor-noise injection applied at replay time (plan §1.4, §6b.2).

Sensor noise does not change the robot's motion, so one Gazebo rollout serves every noise
level: the replay adds noise to the recorded measurements and sets the filter's R to the
same totals (fairness rule).

* Encoders (Gazebo's are noise-free): w~ = w + enc_std * z.
* IMU (Gazebo already adds sigma_gz): extra sigma_add = sigma_gz * sqrt(s^2 - 1), so the total
  std is s * sigma_gz for an IMU noise scale s >= 1.

Normals are drawn for every sample whatever the std, from generators seeded per trial, so
different noise levels on the same trial share the same z sequence (common random numbers).
"""
from __future__ import annotations

import math

import numpy as np


class OfflineNoise:
    def __init__(self, enc_std: float = 0.0, imu_noise_scale: float = 1.0,
                 gyro_std_gz: float = 2.0e-4, accel_std_gz: float = 1.7e-2,
                 enc_seed: int = 0, imu_seed: int = 1):
        if imu_noise_scale < 1.0:
            raise ValueError('imu_noise_scale must be >= 1 (noise can only be added offline)')
        if enc_std < 0.0:
            raise ValueError('enc_std must be >= 0')
        self.enc_std = float(enc_std)
        self.imu_noise_scale = float(imu_noise_scale)
        k = math.sqrt(imu_noise_scale ** 2 - 1.0)
        self.gyro_add = gyro_std_gz * k
        self.accel_add = accel_std_gz * k
        self._enc = np.random.default_rng(enc_seed)
        self._imu = np.random.default_rng(imu_seed)

    def encoders(self, w_right: float, w_left: float) -> tuple[float, float]:
        z = self._enc.standard_normal(2)
        return w_right + self.enc_std * z[0], w_left + self.enc_std * z[1]

    def imu(self, gyro_z: float, accel_x: float) -> tuple[float, float]:
        z = self._imu.standard_normal(2)
        return gyro_z + self.gyro_add * z[0], accel_x + self.accel_add * z[1]


def offline_grid_id(enc_std: float, imu_noise_scale: float) -> str:
    """Directory name for one offline noise setting, e.g. 'enc0_imu1', 'enc0.05_imu4'."""
    return f'enc{enc_std:g}_imu{imu_noise_scale:g}'
