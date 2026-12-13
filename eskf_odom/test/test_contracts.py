"""Tests for the shared interface contracts and the config YAML (milestone M0)."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from eskf_odom import contracts as c

CONFIG_YAML = Path(__file__).resolve().parents[1] / 'config' / 'eskf_configs.yaml'


def test_config_ids_are_the_agreed_six():
    assert c.CONFIG_IDS == ('enc_cv', 'imu_cv', 'encimu_cv', 'enc_cmd', 'imu_cmd', 'encimu_cmd')
    assert c.ALL_IDS[-1] == 'odom'


@pytest.mark.parametrize('cid', c.CONFIG_IDS)
def test_parse_config_id_roundtrip(cid):
    sensor_set, process = c.parse_config_id(cid)
    assert f'{sensor_set}_{process}' == cid


@pytest.mark.parametrize('bad', ['odom', 'enc', 'gps_cv', 'enc_ekf', ''])
def test_parse_config_id_rejects_unknown(bad):
    with pytest.raises(ValueError):
        c.parse_config_id(bad)


def test_yaml_configs_match_contract():
    cfg = yaml.safe_load(CONFIG_YAML.read_text())
    assert tuple(cfg['configs']) == c.CONFIG_IDS
    for cid, spec in cfg['configs'].items():
        sensor_set, process = c.parse_config_id(cid)
        assert spec['process'] == process
        assert tuple(spec['sensors']) == c.SENSOR_SETS[sensor_set]
        assert spec['process'] in cfg['common']['process']


def test_pose_cov_columns_roundtrip():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(3, 3))
    P = A @ A.T
    assert np.allclose(c.columns_to_pose_cov(c.pose_cov_to_columns(P)), P)


def test_ros_cov_layout():
    P = np.array([[1.0, 0.1, 0.2], [0.1, 2.0, 0.3], [0.2, 0.3, 3.0]])
    cov = c.pose_cov_to_ros(P)
    assert len(cov) == 36
    assert cov[0] == 1.0 and cov[7] == 2.0 and cov[35] == 3.0   # x, y, yaw variances
    assert cov[5] == 0.2 and cov[30] == 0.2                      # x-yaw
    assert cov[14] == cov[21] == cov[28] == c.ROS_UNUSED_VARIANCE  # z, roll, pitch
    assert np.allclose(c.ros_to_pose_cov(cov), P)


def test_est_columns_contain_cov_and_are_unique():
    assert set(c.POSE_COV_COLUMNS) <= set(c.EST_COLUMNS)
    assert len(set(c.EST_COLUMNS)) == len(c.EST_COLUMNS)


def test_param_hash_is_order_independent():
    assert c.param_hash({'a': 1, 'b': 0.5}) == c.param_hash({'b': 0.5, 'a': 1})
    assert c.param_hash({'a': 1}) != c.param_hash({'a': 2})


def test_trial_dir_name():
    params = {'wheel_slip': 0.06, 'cmd_noise': 0.01, 'sensor_noise_scale': 1.0, 'rtf': 3.0}
    name = c.trial_dir_name('square_1m', params, 1003)
    assert name.startswith('square_1m__slip0.06_cmd0.01_sns1__s1003-')
    # any untagged param still changes the hash
    assert name != c.trial_dir_name('square_1m', {**params, 'rtf': 1.0}, 1003)


def test_est_path():
    p = c.est_path('/runs/x', 'enc0_imu1', 'encimu_cmd')
    assert p.as_posix() == '/runs/x/est/enc0_imu1/est_encimu_cmd.parquet'
    with pytest.raises(ValueError):
        c.est_path('/runs/x', 'g', 'bogus')


def test_ground_truth_topics_are_recorded():
    assert c.GROUND_TRUTH_TOPICS <= set(c.RECORDED_TOPICS)
