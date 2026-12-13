"""EskfRunner / config tests: event handling, rate limits, timeouts, observability, straight line."""
import math

import numpy as np
import pytest

from eskf_odom import contracts as c
from eskf_odom.core.config import load_runner_configs
from eskf_odom.core.runner import EskfRunner
from eskf_odom.core.state import BG, N, PX, PY, TH, V, W

from sim_utils import simulate


@pytest.fixture(scope='module')
def cfgs():
    return load_runner_configs()


def test_all_six_configs_load(cfgs):
    assert tuple(cfgs) == c.CONFIG_IDS
    for cid, cfg in cfgs.items():
        r = EskfRunner(cfg)
        assert r.use_encoders == ('encoders' in cfg.sensors)
        assert (r.imu_model is not None) == ('gyro' in cfg.sensors)


def test_overrides_and_bad_keys():
    cfg = load_runner_configs(overrides=['common.noise.enc_std=0.05'], ids=['enc_cv'])['enc_cv']
    extra = float(cfg.noise['enc_std_extra'])
    assert EskfRunner(cfg).stds['encoders'] == pytest.approx(math.hypot(0.05, extra))
    cfg = load_runner_configs(overrides={'common.noise.imu_noise_scale': 4.0}, ids=['imu_cv'])['imu_cv']
    stds, n = EskfRunner(cfg).stds, cfg.noise
    assert stds['gyro'] == pytest.approx(math.hypot(4 * 2e-4, float(n['gyro_std_extra'])))
    assert stds['accel'] == pytest.approx(math.hypot(4 * 0.017, float(n['accel_std_extra'])))
    with pytest.raises(KeyError):
        load_runner_configs(overrides=['common.noise.typo=1'])


def test_columns_match_contract(cfgs):
    r = EskfRunner(cfgs['encimu_cmd'])
    r.start(0.0)
    r.on_imu(0.005, 0.0, 0.0)
    cols = r.columns()
    assert tuple(cols) == c.EST_COLUMNS
    assert list(cols['update_type']) == ['predict', 'imu']
    assert list(cols['nis_dof']) == [0, 2]


def test_events_before_start_and_late_events(cfgs):
    r = EskfRunner(cfgs['enc_cmd'])
    r.on_joints(0.1, 1.0, 1.0)          # ignored: not started
    r.on_cmd(0.5, 0.2, 0.0)             # latched before start
    r.start(1.0)
    assert np.allclose(r.command(1.0), [0.2, 0.0])
    r.on_joints(1.02, 0.0, 0.0)
    r.on_joints(1.01, 0.0, 0.0)         # late -> dropped
    assert r.dropped_late == 1


def test_static_imu_calibration():
    ov = {'common.init.gyro_bias_calibration': True, 'common.init.accel_bias_calibration': True}
    cfgs_cal = load_runner_configs(overrides=ov, ids=['imu_cv', 'enc_cv'])
    rng = np.random.default_rng(7)
    r = EskfRunner(cfgs_cal['imu_cv'])
    for k in range(200):                                   # spawn drop transient (outside window)
        r.on_imu(k * 0.005, 0.5, 3.0)
    for k in range(200, 600):                              # 2 s parked at 200 Hz
        r.on_imu(k * 0.005, 0.002 + rng.normal(0, 2e-4), 0.055 + rng.normal(0, 0.017))
    r.start(3.0)
    assert r.calibration == {'n_gyro': 400, 'n_accel': 400}
    assert r.filter.x[BG] == pytest.approx(0.002, abs=1e-4)
    assert r.filter.x[7] == pytest.approx(0.055, abs=5e-3)
    assert r.filter.P[BG, BG] == pytest.approx(float(cfgs_cal['imu_cv'].init['std_bg_calibrated']) ** 2)
    e = EskfRunner(cfgs_cal['enc_cv'])                     # no IMU -> calibration not applied
    e.on_imu(0.0, 0.002, 0.055)
    e.start(1.0)
    assert e.filter.x[BG] == 0.0 and e.filter.x[7] == 0.0


def test_cmd_timeout(cfgs):
    r = EskfRunner(cfgs['enc_cmd'])
    r.on_cmd(0.0, 0.2, 0.3)
    assert np.allclose(r.command(0.9), [0.2, 0.3])
    assert np.allclose(r.command(1.01), [0.0, 0.0])


def test_encoder_rate_limit(cfgs):
    r = EskfRunner(cfgs['enc_cv'])
    r.start(0.0)
    for k in range(1, 501):              # 500 Hz for 1 s
        r.on_joints(k * 0.002, 0.0, 0.0)
    n_enc = sum(1 for row in r.rows if row[-1] == 'encoders')
    assert n_enc == 50


def test_straight_line_noise_free(cfgs):
    """enc_cv, truth at constant 0.2 m/s from t=0 (prior says parked): x(t) = 0.2 t."""
    cfg = cfgs['enc_cv']
    x_true0 = np.zeros(N)
    x_true0[V] = 0.2
    rng = np.random.default_rng(0)
    runner, snaps = simulate(cfg, 5.0, rng, checkpoints=[5.0], x_true0=x_true0, noise=False)
    x_true, x_est, _ = snaps[5.0]
    assert x_true[PX] == pytest.approx(1.0, abs=1e-9)
    assert x_est[PX] == pytest.approx(1.0, abs=2e-3)
    assert abs(x_est[PY]) < 1e-9 and abs(x_est[TH]) < 1e-9


def test_gyro_bias_observability():
    """Parked robot with a 0.003 rad/s gyro bias: only configs that pin omega can see b_g.

    Structural test: noise pinned to precise sensors / small q so 10 s is enough to separate
    b_g; it must not depend on the frozen (measured) noise values."""
    ov = {'common.noise.enc_std_extra': 0.022, 'common.noise.gyro_std_extra': 0.0,
          'common.process.cv.q_omega': 0.01, 'common.process.cmd.q_omega': 1e-3,
          'common.init.gyro_bias_calibration': False}
    cfgs = load_runner_configs(overrides=ov, ids=['imu_cv', 'encimu_cv', 'imu_cmd'])

    def p_bg_ratio(cid, cmd_zero=True):
        cfg = cfgs[cid]
        x_true0 = np.zeros(N)
        x_true0[BG] = 0.003
        runner, _ = simulate(cfg, 10.0, np.random.default_rng(3), command=lambda t: (0.0, 0.0),
                             x_true0=x_true0, noise=True)
        p0 = float(cfg.init['std_bg']) ** 2
        return runner.filter.P[BG, BG] / p0, runner.filter.x[BG]

    ratio_imu_cv, _ = p_bg_ratio('imu_cv')
    ratio_encimu_cv, bg_encimu = p_bg_ratio('encimu_cv')
    ratio_imu_cmd, bg_imu_cmd = p_bg_ratio('imu_cmd')
    assert ratio_imu_cv > 0.5                          # gyro alone: omega + b_g inseparable
    assert ratio_encimu_cv < 0.01 and bg_encimu == pytest.approx(0.003, abs=5e-4)
    assert ratio_imu_cmd < 0.01 and bg_imu_cmd == pytest.approx(0.003, abs=5e-4)
