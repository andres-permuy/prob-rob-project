"""Actuation (cmd_vel) noise, pure and seeded. Used by the cmd_vel_noise_injector node.

Fixes relative to prob-rob-lab ``cmd_vel_noise_injector.py`` (MIT):
  * seeded numpy Generator (reproducible trials) instead of the global ``random`` module,
  * symmetric clipping (the original ``min(v, 0.5)`` never limited negative commands),
  * no noise on an exactly-zero command unless ``noise_when_stopped`` (otherwise the parked
    robot jitters and corrupts the pre-start IMU calibration window).
"""
from __future__ import annotations

import numpy as np


def noisy_command(v: float, w: float, rng: np.random.Generator, std_v: float, std_w: float,
                  v_max: float = 0.26, w_max: float = 1.82,
                  noise_when_stopped: bool = False) -> tuple[float, float]:
    v = float(np.clip(v, -v_max, v_max))
    w = float(np.clip(w, -w_max, w_max))
    if v == 0.0 and w == 0.0 and not noise_when_stopped:
        return 0.0, 0.0
    if std_v > 0.0:
        v += float(rng.normal(0.0, std_v))
    if std_w > 0.0:
        w += float(rng.normal(0.0, std_w))
    return v, w


def derive_seeds(seed: int, n: int = 3) -> list[int]:
    """Independent child seeds: [cmd_noise, encoder_noise, spare] (numpy SeedSequence)."""
    return [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(int(seed)).spawn(n)]
