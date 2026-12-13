"""ESKF filter tests: covariance growth, inject/reset, sequential vs stacked updates."""
import math

import numpy as np
import pytest

from eskf_odom.core.eskf import ESKF
from eskf_odom.core.measurement_models import EncoderModel, GyroModel, StackedModel
from eskf_odom.core.process_models import ConstantVelocityModel
from eskf_odom.core.state import BG, N, TH, W, boxplus, wrap


def test_wrap_and_boxplus_cross_pi():
    assert wrap(math.pi + 0.1) == pytest.approx(-math.pi + 0.1)
    assert wrap(-math.pi - 0.1) == pytest.approx(math.pi - 0.1)
    x = np.zeros(N)
    x[TH] = 3.1
    dx = np.zeros(N)
    dx[TH] = 0.1
    assert boxplus(x, dx)[TH] == pytest.approx(3.2 - 2 * math.pi)


def test_zero_motion_covariance_closed_form():
    q_w = 0.5
    model = ConstantVelocityModel(q_omega=q_w, q_a=0.1)
    s_th0, s_w0 = 1e-3, 0.01
    P0 = np.diag([1e-6, 1e-6, s_th0 ** 2, 1e-4, s_w0 ** 2, 1e-2, 1e-6, 1e-4])
    f = ESKF(np.zeros(N), P0, max_dt=0.005)
    traces = []
    for _ in range(40):                                  # 4 s in 0.1 s chunks
        f.predict(model, [0.0, 0.0], 0.1)
        traces.append(np.trace(f.P))
        assert np.allclose(f.P, f.P.T)
        assert np.min(np.linalg.eigvalsh(f.P)) > -1e-12
    t = 4.0
    expected = s_th0 ** 2 + s_w0 ** 2 * t ** 2 + q_w * t ** 3 / 3
    assert f.P[TH, TH] == pytest.approx(expected, rel=0.01)
    assert np.all(np.diff(traces) > 0)
    assert np.allclose(f.x, 0.0)                          # nominal unchanged at rest


def test_update_injects_across_pi_and_reset_keeps_cov():
    x = np.zeros(N)
    x[TH] = 3.1
    f = ESKF(x, np.eye(N) * 0.01)
    H = np.zeros((1, N))
    H[0, TH] = 1.0
    f.update_linearized(H, np.array([0.1]), np.array([[1e-12]]))
    assert f.x[TH] == pytest.approx(3.2 - 2 * math.pi, abs=1e-6)
    assert np.array_equal(ESKF.reset_jacobian(np.ones(N)), np.eye(N))
    P_before = f.P.copy()
    f._reset(np.ones(N))
    assert np.array_equal(f.P, P_before)


def test_sequential_equals_stacked_update():
    rng = np.random.default_rng(1)
    Araw = rng.normal(size=(N, N))
    P0 = Araw @ Araw.T * 0.01 + np.eye(N) * 1e-4
    x0 = rng.normal(size=N) * 0.1
    enc, gyro = EncoderModel(0.033, 0.287), GyroModel()
    R_enc, R_g = np.eye(2) * 0.022 ** 2, np.array([[2e-4 ** 2]])
    z_enc, z_g = np.array([5.0, 4.0]), np.array([0.3])

    seq = ESKF(x0, P0)
    seq.update(enc, z_enc, R_enc)
    seq.update(gyro, z_g, R_g)

    stk = ESKF(x0, P0)
    R = np.zeros((3, 3))
    R[:2, :2], R[2:, 2:] = R_enc, R_g
    stk.update(StackedModel([enc, gyro]), np.concatenate([z_enc, z_g]), R)

    assert np.allclose(seq.x, stk.x, atol=1e-10)
    assert np.allclose(seq.P, stk.P, atol=1e-12)


def test_nis_of_exact_measurement_is_zero():
    f = ESKF(np.zeros(N), np.eye(N) * 0.01)
    res = f.update(GyroModel(), [0.0], [[1e-4]])
    assert res.nis == pytest.approx(0.0)
    assert np.allclose(res.dx, 0.0)
