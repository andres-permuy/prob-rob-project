"""Interface contracts shared by the simulation, estimator, and evaluation parts (plan §3).

This module is the single source of truth for:
  * configuration ids (used in YAML, file names, plot legends),
  * the estimator output schema (``est_<cfg>.parquet``),
  * the trial-directory layout and naming,
  * the recorded topic list,
  * the mapping between our 3x3 [x, y, theta] covariance and the ROS 6x6 layout.

ROS-free on purpose: imported by the rclpy node, by the offline replay, and by the
evaluation package on machines without ROS.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np

# --------------------------------------------------------------------------- configs
SENSOR_SETS: dict[str, tuple[str, ...]] = {
    'enc': ('encoders',),
    'imu': ('gyro', 'accel'),
    'encimu': ('encoders', 'gyro', 'accel'),
}
PROCESS_MODELS: tuple[str, ...] = ('cv', 'cmd')

CONFIG_IDS: tuple[str, ...] = tuple(
    f'{s}_{p}' for p in PROCESS_MODELS for s in SENSOR_SETS)
# -> ('enc_cv', 'imu_cv', 'encimu_cv', 'enc_cmd', 'imu_cmd', 'encimu_cmd')

BASELINE_ID = 'odom'  # stock DiffDrive /odom; no covariance -> excluded from NEES
ALL_IDS: tuple[str, ...] = CONFIG_IDS + (BASELINE_ID,)


def parse_config_id(config_id: str) -> tuple[str, str]:
    """Split a config id into (sensor_set, process_model), e.g. 'encimu_cmd' -> ('encimu', 'cmd')."""
    sensor_set, sep, process = config_id.rpartition('_')
    if not sep or sensor_set not in SENSOR_SETS or process not in PROCESS_MODELS:
        raise ValueError(f'unknown config id {config_id!r}; expected one of {CONFIG_IDS}')
    return sensor_set, process


# --------------------------------------------------------------------------- estimator output
POSE_COV_COLUMNS: tuple[str, ...] = ('Pxx', 'Pxy', 'Pxt', 'Pyy', 'Pyt', 'Ptt')
EST_COLUMNS: tuple[str, ...] = (
    't',                                   # sim time [s] (header.stamp)
    'x', 'y', 'theta',                     # pose in odom == world-anchored frame
    'v', 'omega', 'a', 'b_g', 'b_a',       # velocity states and IMU biases
    *POSE_COV_COLUMNS,                     # [x, y, theta] block, additive world-frame error state
    'nis',                                 # NIS of the update that produced the row (NaN after predict-only)
    'nis_dof',                             # measurement dimension of that update (0 after predict-only)
    'update_type',                         # 'predict' | 'encoders' | 'imu'
)
UPDATE_TYPES: tuple[str, ...] = ('predict', 'encoders', 'imu')


def pose_cov_to_columns(P3: np.ndarray) -> dict[str, float]:
    """3x3 [x, y, theta] covariance -> the six unique parquet columns."""
    P3 = np.asarray(P3, dtype=float)
    if P3.shape != (3, 3):
        raise ValueError(f'expected 3x3 covariance, got {P3.shape}')
    return {'Pxx': P3[0, 0], 'Pxy': P3[0, 1], 'Pxt': P3[0, 2],
            'Pyy': P3[1, 1], 'Pyt': P3[1, 2], 'Ptt': P3[2, 2]}


def columns_to_pose_cov(row: Mapping[str, float]) -> np.ndarray:
    """Inverse of :func:`pose_cov_to_columns` (symmetric 3x3)."""
    xx, xy, xt, yy, yt, tt = (float(row[c]) for c in POSE_COV_COLUMNS)
    return np.array([[xx, xy, xt], [xy, yy, yt], [xt, yt, tt]])


# ROS 6x6 pose covariance order is [x, y, z, roll, pitch, yaw]; ours is [x, y, theta].
ROS_POSE_INDEX: tuple[int, int, int] = (0, 1, 5)
ROS_UNUSED_VARIANCE = 1.0e6  # z, roll, pitch: "unknown" (planar estimator)


def pose_cov_to_ros(P3: np.ndarray) -> list[float]:
    """3x3 [x, y, theta] covariance -> row-major 36-element ROS pose covariance."""
    P3 = np.asarray(P3, dtype=float)
    cov = np.zeros((6, 6))
    for k in (2, 3, 4):
        cov[k, k] = ROS_UNUSED_VARIANCE
    idx = ROS_POSE_INDEX
    for i in range(3):
        for j in range(3):
            cov[idx[i], idx[j]] = P3[i, j]
    return cov.reshape(-1).tolist()


def ros_to_pose_cov(cov36) -> np.ndarray:
    """Row-major 36-element ROS pose covariance -> 3x3 [x, y, theta] block."""
    cov = np.asarray(cov36, dtype=float).reshape(6, 6)
    return cov[np.ix_(ROS_POSE_INDEX, ROS_POSE_INDEX)].copy()


# --------------------------------------------------------------------------- recorded topics
# All stamps are sim time; analysis uses header.stamp, never bag receive time.
RECORDED_TOPICS: dict[str, str] = {
    '/imu': 'sensor_msgs/msg/Imu',
    '/joint_states': 'sensor_msgs/msg/JointState',
    '/cmd_vel': 'geometry_msgs/msg/TwistStamped',        # intended command (filter input)
    '/cmd_vel_noisy': 'geometry_msgs/msg/TwistStamped',  # what the robot actually received
    '/odom': 'nav_msgs/msg/Odometry',                    # DiffDrive baseline
    '/tb3/ground_truth/odom': 'nav_msgs/msg/Odometry',   # OdometryPublisher (evaluation only)
    '/tb3/ground_truth/pose': 'geometry_msgs/msg/PoseStamped',
    '/clock': 'rosgraph_msgs/msg/Clock',
    '/tf_static': 'tf2_msgs/msg/TFMessage',
    '/trajectory/status': 'std_msgs/msg/String',         # JSON segment / start / end markers
}
GROUND_TRUTH_TOPICS: frozenset[str] = frozenset(
    {'/tb3/ground_truth/odom', '/tb3/ground_truth/pose'})  # must never reach an estimator
WHEEL_JOINTS: tuple[str, str] = ('wheel_right_joint', 'wheel_left_joint')

# --------------------------------------------------------------------------- trial directory
METADATA_FILE = 'metadata.yaml'
PLAYER_RESULT_FILE = 'player_result.yaml'
DONE_FILE = 'DONE'
BAG_DIR = 'bag'
EST_DIR = 'est'
WORLD_SDF = 'world.sdf'
MODEL_SDF = 'model.sdf'

# Short tags used in directory names, in this order.
PARAM_TAGS: tuple[tuple[str, str], ...] = (
    ('wheel_slip', 'slip'),
    ('cmd_noise', 'cmd'),
    ('sensor_noise_scale', 'sns'),
)


def param_hash(params: Mapping[str, object], length: int = 8) -> str:
    """Stable short hash of a parameter dict (key order does not matter)."""
    blob = json.dumps(dict(params), sort_keys=True, default=str, separators=(',', ':'))
    return hashlib.sha1(blob.encode('utf-8')).hexdigest()[:length]


def _fmt(value: object) -> str:
    if isinstance(value, float):
        if math.isfinite(value) and value == int(value):
            return str(int(value))
        return f'{value:g}'
    return str(value)


def trial_dir_name(trajectory: str, params: Mapping[str, object], seed: int) -> str:
    """e.g. 'square_1m__slip0.06_cmd0.01_sns1__s1003-1a2b3c4d'.

    The hash covers *all* params (not only the tagged ones), so two trials that differ
    in any setting never share a directory.
    """
    tags = '_'.join(f'{tag}{_fmt(params[key])}' for key, tag in PARAM_TAGS if key in params)
    full = {'trajectory': trajectory, 'seed': int(seed), **params}
    return f'{trajectory}__{tags}__s{int(seed)}-{param_hash(full)}'


def est_path(trial_dir: str | Path, offline_grid_id: str, config_id: str) -> Path:
    """Where replay_bag writes one config's estimate for one offline noise setting."""
    if config_id not in ALL_IDS:
        raise ValueError(f'unknown config id {config_id!r}')
    return Path(trial_dir) / EST_DIR / offline_grid_id / f'est_{config_id}.parquet'
