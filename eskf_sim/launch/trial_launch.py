"""One headless trial: Gazebo + robot + bridge + noise + recorder + trajectory player.

    ros2 launch eskf_sim trial_launch.py out_dir:=/path/to/trial trajectory:=square_1m \
        seed:=1 wheel_slip:=0.12 cmd_noise:=0.01 rtf:=3

Writes into out_dir: world.sdf, model.sdf, bridge.yaml (patched files actually used),
trajectory.yaml (copy), metadata.yaml, player_result.yaml, bag/ (mcap). The launch shuts
itself down when the trajectory player exits (SIGINT lets rosbag2 finalize the mcap), or
after wall_timeout. Validate afterwards with ``ros2 run eskf_sim validate_bag <out_dir>``.

GZ_PARTITION / ROS_DOMAIN_ID isolation is set by the caller's environment (run_sweep); if
GZ_PARTITION is unset, a partition derived from out_dir is used.
"""
import hashlib
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, IncludeLaunchDescription,
                            OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable, TimerAction)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetParameter

from eskf_odom import contracts as c
from eskf_sim.command_noise import derive_seeds
from eskf_sim.sdf_patch import MODEL_NAME, WORLD_NAME, write_trial_files
from eskf_sim.trajectory import load_trajectory, resolve_trajectory

ARGS = {
    'out_dir': ('', 'trial output directory (required, must not contain a bag/)'),
    'trajectory': ('square_1m', 'library name or path to a trajectory YAML'),
    'seed': ('1', 'trial seed (gz --seed and derived noise seeds)'),
    'wheel_slip': ('none', 'WheelSlip compliance, or none'),
    'cmd_noise': ('0.0', 'actuation noise std on v [m/s] and w [rad/s]'),
    'sensor_noise_scale': ('1.0', 'Gazebo-side IMU noise multiplier (keep 1; plan §1.4)'),
    'rtf': ('3.0', 'real-time factor (Phase 0: 3 is clean)'),
    'engine': ('dart', 'physics engine (Phase 0: dart only)'),
    'wall_timeout': ('0', 'wall seconds before forced shutdown (0 = auto)'),
}


def _git_state(path: Path) -> dict:
    try:
        root = subprocess.run(['git', '-C', str(path), 'rev-parse', '--show-toplevel'],
                              capture_output=True, text=True, timeout=10).stdout.strip()
        head = subprocess.run(['git', '-C', root, 'rev-parse', 'HEAD'],
                              capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(['git', '-C', root, '-c', 'core.fileMode=false', 'status',
                                '--porcelain', '--untracked-files=no'],
                               capture_output=True, text=True, timeout=30).stdout.strip() != ''
        return {'commit': head or 'unknown', 'dirty': dirty}
    except Exception:
        return {'commit': 'unknown', 'dirty': None}


def _gz_version() -> str:
    try:
        return subprocess.run(['gz', 'sim', '--versions'], capture_output=True, text=True,
                              timeout=20).stdout.strip().splitlines()[0]
    except Exception:
        return 'unknown'


def _setup(context, *args, **kwargs):
    a = {k: LaunchConfiguration(k).perform(context) for k in ARGS}
    if not a['out_dir']:
        raise RuntimeError('out_dir:=... is required')
    out = Path(a['out_dir']).expanduser().resolve()
    if (out / c.BAG_DIR).exists():
        raise RuntimeError(f'{out / c.BAG_DIR} already exists (rosbag2 will not overwrite)')
    out.mkdir(parents=True, exist_ok=True)

    seed = int(a['seed'])
    cmd_seed, enc_seed, spare_seed = derive_seeds(seed)
    slip = None if a['wheel_slip'].lower() in ('none', '', 'null') else float(a['wheel_slip'])
    rtf = float(a['rtf'])
    cmd_noise = float(a['cmd_noise'])
    traj_path = resolve_trajectory(a['trajectory'])
    traj = load_trajectory(traj_path)
    shutil.copyfile(traj_path, out / 'trajectory.yaml')
    files = write_trial_files(out, rtf=rtf, engine=a['engine'], cmd_topic='cmd_vel_noisy',
                              wheel_slip=slip, imu_noise_scale=float(a['sensor_noise_scale']))
    wall_timeout = float(a['wall_timeout']) or 90.0 + 3.0 * traj.total_s / max(rtf, 0.5)

    params = {'wheel_slip': slip if slip is not None else 0.0, 'cmd_noise': cmd_noise,
              'sensor_noise_scale': float(a['sensor_noise_scale']), 'rtf': rtf,
              'engine': a['engine'], 'wheel_slip_enabled': slip is not None}
    meta = {
        'trial_id': out.name, 'trajectory': traj.name, 'trajectory_sha256': traj.sha256,
        'trajectory_duration_s': traj.duration, 'trajectory_path_length_m': traj.path_length(),
        'seed': seed, 'derived_seeds': {'cmd_noise': cmd_seed, 'encoder_noise': enc_seed,
                                        'spare': spare_seed},
        'params': params, 'param_hash': c.param_hash({'trajectory': traj.name, 'seed': seed, **params}),
        'git': _git_state(Path(__file__).resolve().parent),
        'ros_distro': os.environ.get('ROS_DISTRO', 'unknown'), 'gz_version': _gz_version(),
        'host': platform.node(), 'created_wall': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'env': {k: os.environ.get(k) for k in ('ROS_DOMAIN_ID', 'GZ_PARTITION', 'RMW_IMPLEMENTATION')},
        'wall_timeout_s': wall_timeout,
    }
    (out / c.METADATA_FILE).write_text(yaml.safe_dump(meta, sort_keys=False))

    tb3 = get_package_share_directory('turtlebot3_gazebo')
    gz_env = os.environ.get('GZ_SIM_RESOURCE_PATH', '')
    os.environ['TURTLEBOT3_MODEL'] = MODEL_NAME   # read by the included launch at generation time
    actions = [
        SetEnvironmentVariable('TURTLEBOT3_MODEL', MODEL_NAME),
        SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH',
                               os.path.join(tb3, 'models') + (':' + gz_env if gz_env else '')),
    ]
    if not os.environ.get('GZ_PARTITION'):
        actions.append(SetEnvironmentVariable(
            'GZ_PARTITION', 'trial_' + hashlib.sha1(str(out).encode()).hexdigest()[:10]))
    actions.append(SetParameter(name='use_sim_time', value=True))

    gz = ExecuteProcess(
        cmd=['gz', 'sim', '-s', '-r', '-v', '1', '--seed', str(seed), str(files['world'])],
        name='gz_sim', output='log', sigterm_timeout='10', sigkill_timeout='5')
    recorder = ExecuteProcess(
        cmd=['ros2', 'bag', 'record', '-s', 'mcap', '--storage-preset-profile', 'zstd_fast',
             '--use-sim-time', '-o', str(out / c.BAG_DIR), '--topics', *c.RECORDED_TOPICS],
        name='recorder', output='log', sigterm_timeout='15', sigkill_timeout='5')
    player = Node(package='eskf_sim', executable='trajectory_player', name='trajectory_player',
                  output='screen',
                  parameters=[{'trajectory': str(traj_path),
                               'result_file': str(out / c.PLAYER_RESULT_FILE)}])
    actions += [
        gz,
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(tb3, 'launch', 'robot_state_publisher.launch.py')),
            launch_arguments={'use_sim_time': 'true'}.items()),
        recorder,
        Node(package='ros_gz_sim', executable='create', output='log',
             arguments=['-world', WORLD_NAME, '-file', str(files['model']), '-name', MODEL_NAME,
                        '-z', '0.01']),
        Node(package='ros_gz_bridge', executable='parameter_bridge', output='log',
             parameters=[{'config_file': str(files['bridge'])}]),
        Node(package='eskf_sim', executable='gt_relay', output='log'),
        Node(package='eskf_sim', executable='cmd_vel_noise_injector', output='log',
             parameters=[{'std_v': cmd_noise, 'std_w': cmd_noise, 'seed': cmd_seed}]),
        player,
        RegisterEventHandler(OnProcessExit(
            target_action=player,
            on_exit=[EmitEvent(event=Shutdown(reason='trajectory finished'))])),
        TimerAction(period=wall_timeout,
                    actions=[EmitEvent(event=Shutdown(reason='wall timeout'))]),
    ]
    return actions


def generate_launch_description():
    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=v, description=d) for k, (v, d) in ARGS.items()]
        + [OpaqueFunction(function=_setup)])
