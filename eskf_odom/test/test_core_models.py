"""Process / measurement model tests: finite-difference Jacobians, analytic motion."""
import math

import numpy as np
import pytest

from eskf_odom.core.eskf import ESKF
from eskf_odom.core.measurement_models import AccelModel, EncoderModel, GyroModel, StackedModel
from eskf_odom.core.process_models import CmdModel, ConstantVelocityModel
from eskf_odom.core.state import A, N, PX, PY, TH, V, W, boxminus, boxplus

CV = ConstantVelocityModel(q_omega=2.0, q_a=2.0, q_v=1e-4, bg_rw=1e-5, ba_rw=1e-3)
CMD = CmdModel(G_v=1.0, a_max=1.0, tau_v_track=0.02, G_w=1.0085, tau_w=0.0212,
               sigma_u=[0.004449, 0.004392], q_v=1e-4, q_omega=1e-3, bg_rw=1e-5, ba_rw=1e-3)


def numeric_F(model, x, u, dt, eps=1e-6):
    F = np.zeros((N, N))
    for j in range(N):
        e = np.zeros(N)
        e[j] = eps
        xp = model.step(boxplus(x, e), u, dt)[0]
        xm = model.step(boxplus(x, -e), u, dt)[0]
        F[:, j] = boxminus(xp, xm) / (2 * eps)
    return F


# state: [px, py, theta, v, omega, a, b_g, b_a]
CASES = [
    ('cv_moving', CV, np.array([0.3, -0.2, 2.9, 0.18, 0.7, 0.3, 0.002, 0.05]), [0.0, 0.0], 0.005),
    ('cv_large_dt', CV, np.array([1.0, 2.0, -1.0, 0.2, -0.4, -0.1, 0.0, 0.0]), [0.0, 0.0], 0.05),
    ('cmd_tracking', CMD, np.array([0.1, 0.1, 0.5, 0.195, 0.45, 0.0, 0.001, 0.05]), [0.2, 0.5], 0.005),
    ('cmd_saturated', CMD, np.array([0.0, 0.0, 3.1, 0.0, 0.0, 0.0, 0.0, 0.0]), [0.2, -0.5], 0.005),
    ('cmd_saturated_decel', CMD, np.array([0.0, 0.0, -0.3, 0.2, 0.3, 0.0, 0.0, 0.0]), [0.0, 0.3], 0.005),
]


@pytest.mark.parametrize('name,model,x,u,dt', CASES, ids=[c[0] for c in CASES])
def test_process_jacobian_matches_finite_difference(name, model, x, u, dt):
    _, F, Qd = model.step(x, np.array(u), dt)
    assert np.allclose(F, numeric_F(model, x, np.array(u), dt), atol=1e-6), name
    assert np.allclose(Qd, Qd.T) and np.min(np.linalg.eigvalsh(Qd)) >= -1e-15


@pytest.mark.parametrize('model', [EncoderModel(0.033, 0.287), GyroModel(), AccelModel(0.0),
                                   AccelModel(-0.032),
                                   StackedModel([GyroModel(), AccelModel(0.01)])],
                         ids=['enc', 'gyro', 'accel', 'accel_lever', 'stacked'])
def test_measurement_jacobian_matches_finite_difference(model):
    x = np.array([0.4, -1.0, 1.2, 0.15, 0.6, 0.2, 0.003, -0.04])
    eps = 1e-6
    Hn = np.column_stack([(model.h(boxplus(x, eps * np.eye(N)[j])) -
                           model.h(boxplus(x, -eps * np.eye(N)[j]))) / (2 * eps) for j in range(N)])
    assert np.allclose(model.H(x), Hn, atol=1e-8)


def test_encoder_model_kinematics():
    enc = EncoderModel(0.033, 0.287)
    x = np.zeros(N)
    x[V], x[W] = 0.2, 0.5
    w_r, w_l = enc.h(x)
    assert w_r > w_l                                   # CCW turn: right wheel faster
    assert 0.033 * (w_r + w_l) / 2 == pytest.approx(0.2)
    assert 0.033 * (w_r - w_l) / 0.287 == pytest.approx(0.5)


def test_cv_constant_arc_closes_circle():
    v, w = 0.2, 0.5
    x0 = np.zeros(N)
    x0[V], x0[W] = v, w
    f = ESKF(x0, np.eye(N) * 1e-6, max_dt=0.005)
    f.predict(CV, [0.0, 0.0], 2 * math.pi / w)          # one full period
    assert np.hypot(f.x[PX], f.x[PY]) < 1e-5
    assert abs(f.x[TH]) < 1e-9
    f2 = ESKF(x0, np.eye(N) * 1e-6)
    f2.predict(CV, [0.0, 0.0], math.pi / w)            # half period -> (0, 2r)
    assert f2.x[PX] == pytest.approx(0.0, abs=1e-5)
    assert f2.x[PY] == pytest.approx(2 * v / w, abs=1e-5)


def test_cmd_model_acceleration_limited_ramp():
    f = ESKF(np.zeros(N), np.eye(N) * 1e-6, max_dt=0.005)
    f.predict(CMD, [0.2, 0.0], 0.1)
    assert f.x[V] == pytest.approx(0.1, abs=1e-9)       # 1.0 m/s^2 for 0.1 s
    assert f.x[A] == pytest.approx(1.0)
    f.predict(CMD, [0.2, 0.0], 0.9)                    # total 1.0 s
    assert f.x[V] == pytest.approx(0.2, abs=1e-6)
    assert abs(f.x[A]) < 1e-3
    # ideal ramp: 0.2*1 - 0.2^2/2 = 0.18; the short exponential tail costs < 1.5 mm
    assert 0.1785 < f.x[PX] < 0.1801


def test_cmd_model_angular_lag_matches_lab4():
    f = ESKF(np.zeros(N), np.eye(N) * 1e-6, max_dt=0.001)
    f.predict(CMD, [0.0, 1.0], 0.0212)                 # 90 % time constant
    assert f.x[W] == pytest.approx(0.9 * 1.0085, rel=1e-6)
