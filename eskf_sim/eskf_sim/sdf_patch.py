"""Generate the world SDF, patched TurtleBot3 model SDF, and ros_gz bridge config for one trial.

Pure string -> string functions (unit-tested without ROS/Gazebo), plus a small CLI:

    python3 -m eskf_sim.sdf_patch --out DIR [--rtf 1] [--wheel-slip 0.06] [--engine dart|bullet-featherstone]

Model patching is derived from prob-rob-lab ``spawn_turtlebot3_noisy_launch.py`` (MIT,
I. Hadzic / A. Permuy et al.); see THIRD_PARTY.md. Differences: rendering sensors are removed
(headless, faster), a ground-truth OdometryPublisher is added, the bridge config is generated
explicitly instead of string-replacing the upstream file, and nothing is written to /tmp.
"""
from __future__ import annotations

import argparse
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

MODEL_NAME = 'waffle_pi'
WORLD_NAME = 'default'
GT_GZ_TOPIC = f'/model/{MODEL_NAME}/ground_truth_odom'
GT_ROS_TOPIC = '/tb3/ground_truth/odom'
RENDERING_SENSOR_TYPES = ('camera', 'wideanglecamera', 'depth_camera', 'rgbd_camera',
                          'gpu_lidar', 'gpu_ray', 'lidar', 'ray')
PHYSICS_ENGINES = {
    'dart': None,  # gz-sim default (gz-physics-dartsim-plugin)
    'bullet-featherstone': 'gz-physics-bullet-featherstone-plugin',
}


# --------------------------------------------------------------------------- helpers
def _set_text(parent: ET.Element, tag: str, text: str) -> ET.Element:
    elem = parent.find(tag)
    if elem is None:
        elem = ET.SubElement(parent, tag)
    elem.text = text
    return elem


def _plugins(model: ET.Element, needle: str) -> list[ET.Element]:
    return [p for p in model.findall('plugin')
            if needle in p.get('name', '') or needle.lower() in p.get('filename', '').lower()]


# --------------------------------------------------------------------------- model
def patch_model_sdf(
    sdf_text: str,
    *,
    cmd_topic: str = 'cmd_vel_noisy',
    wheel_slip: float | None = None,
    wheel_normal_force: float = 18.0,
    contact_slip: float | None = None,
    imu_noise_scale: float = 1.0,
    gt_topic: str = GT_GZ_TOPIC,
    gt_rate_hz: float = 100.0,
    strip_rendering_sensors: bool = True,
) -> str:
    """Return the patched TurtleBot3 model SDF.

    Args:
        cmd_topic: gz topic the DiffDrive plugin listens on.
        wheel_slip: WheelSlip compliance (lateral = longitudinal). None = no WheelSlip system.
        contact_slip: ODE <slip1>/<slip2> on wheel collisions. None = leave unchanged.
        imu_noise_scale: multiplies every IMU <stddev> (Gazebo-side noise; keep 1.0, plan §1.4).
        gt_topic / gt_rate_hz: ground-truth OdometryPublisher output.
        strip_rendering_sensors: drop camera/lidar sensors (headless, faster).
    """
    root = ET.fromstring(sdf_text)
    model = root.find('model')
    if model is None:
        raise ValueError('no <model> element in SDF')

    if strip_rendering_sensors:
        for link in model.findall('link'):
            for sensor in list(link.findall('sensor')):
                if sensor.get('type', '') in RENDERING_SENSOR_TYPES:
                    link.remove(sensor)

    imu_sensors = [s for s in model.iter('sensor') if s.get('type') == 'imu']
    if not imu_sensors:
        raise ValueError('model has no IMU sensor')
    if imu_noise_scale != 1.0:
        for sensor in imu_sensors:
            for sd in sensor.iter('stddev'):
                sd.text = f'{float(sd.text) * imu_noise_scale:.8g}'

    diff = _plugins(model, 'DiffDrive')
    if len(diff) != 1:
        raise ValueError(f'expected exactly one DiffDrive plugin, found {len(diff)}')
    _set_text(diff[0], 'topic', cmd_topic)
    wheel_radius = float(diff[0].findtext('wheel_radius', '0.033'))

    if contact_slip is not None:
        for link in model.findall('link'):
            if not link.get('name', '').startswith('wheel_'):
                continue
            for ode in link.findall('collision/surface/friction/ode'):
                _set_text(ode, 'slip1', f'{contact_slip:.6g}')
                _set_text(ode, 'slip2', f'{contact_slip:.6g}')

    for old in _plugins(model, 'WheelSlip'):
        model.remove(old)
    if wheel_slip is not None:
        ws = ET.SubElement(model, 'plugin', {
            'filename': 'gz-sim-wheel-slip-system', 'name': 'gz::sim::systems::WheelSlip'})
        for wheel in ('wheel_left_link', 'wheel_right_link'):
            w = ET.SubElement(ws, 'wheel', {'link_name': wheel})
            _set_text(w, 'slip_compliance_lateral', f'{wheel_slip:.6g}')
            _set_text(w, 'slip_compliance_longitudinal', f'{wheel_slip:.6g}')
            _set_text(w, 'wheel_normal_force', f'{wheel_normal_force:.6g}')
            _set_text(w, 'wheel_radius', f'{wheel_radius:.6g}')

    for old in _plugins(model, 'OdometryPublisher'):
        model.remove(old)
    op = ET.SubElement(model, 'plugin', {
        'filename': 'gz-sim-odometry-publisher-system',
        'name': 'gz::sim::systems::OdometryPublisher'})
    _set_text(op, 'odom_frame', 'world')
    _set_text(op, 'robot_base_frame', 'base_footprint')
    _set_text(op, 'odom_topic', gt_topic)
    _set_text(op, 'tf_topic', f'/model/{MODEL_NAME}/ground_truth_tf')
    _set_text(op, 'odom_publish_frequency', f'{gt_rate_hz:g}')
    _set_text(op, 'dimensions', '3')   # keep roll/pitch for flip detection

    ET.indent(root)
    return ET.tostring(root, encoding='unicode', xml_declaration=True)


# --------------------------------------------------------------------------- world
def make_world_sdf(*, rtf: float = 1.0, max_step: float = 0.002, engine: str = 'dart',
                   world_name: str = WORLD_NAME) -> str:
    """Minimal headless world: physics, user commands (spawning), IMU system, local ground plane.

    No rendering Sensors system (IMU is served by the Imu system) and no Fuel downloads.
    ``rtf <= 0`` requests as-fast-as-possible (verified in M1).
    """
    if engine not in PHYSICS_ENGINES:
        raise ValueError(f'engine must be one of {list(PHYSICS_ENGINES)}')
    engine_lib = PHYSICS_ENGINES[engine]
    engine_xml = (f'<engine><filename>{engine_lib}</filename></engine>' if engine_lib else '')
    return f"""<?xml version="1.0" ?>
<sdf version="1.8">
  <world name="{world_name}">
    <!-- gz-sim ignores physics/@type; the engine is chosen by the Physics plugin below -->
    <physics name="default_physics" type="ode">
      <max_step_size>{max_step:g}</max_step_size>
      <real_time_factor>{rtf:g}</real_time_factor>
    </physics>
    <gravity>0 0 -9.8</gravity>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics">{engine_xml}</plugin>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>100 100</size></plane></geometry>
          <surface><friction><ode><mu>100</mu><mu2>50</mu2></ode></friction></surface>
        </collision>
        <visual name="visual">
          <geometry><plane><normal>0 0 1</normal><size>100 100</size></plane></geometry>
        </visual>
      </link>
    </model>
  </world>
</sdf>
"""


# --------------------------------------------------------------------------- bridge
def make_bridge_config(*, cmd_topic: str = 'cmd_vel_noisy', gt_gz_topic: str = GT_GZ_TOPIC,
                       gt_ros_topic: str = GT_ROS_TOPIC) -> list[dict]:
    """Explicit ros_gz parameter_bridge config (no camera/lidar)."""
    def entry(ros, gz, ros_type, gz_type, direction):
        return {'ros_topic_name': ros, 'gz_topic_name': gz, 'ros_type_name': ros_type,
                'gz_type_name': gz_type, 'direction': direction}
    return [
        entry('clock', 'clock', 'rosgraph_msgs/msg/Clock', 'gz.msgs.Clock', 'GZ_TO_ROS'),
        entry('joint_states', 'joint_states', 'sensor_msgs/msg/JointState', 'gz.msgs.Model', 'GZ_TO_ROS'),
        entry('odom', 'odom', 'nav_msgs/msg/Odometry', 'gz.msgs.Odometry', 'GZ_TO_ROS'),
        entry('tf', 'tf', 'tf2_msgs/msg/TFMessage', 'gz.msgs.Pose_V', 'GZ_TO_ROS'),
        entry('imu', 'imu', 'sensor_msgs/msg/Imu', 'gz.msgs.IMU', 'GZ_TO_ROS'),
        entry(cmd_topic, cmd_topic, 'geometry_msgs/msg/TwistStamped', 'gz.msgs.Twist', 'ROS_TO_GZ'),
        entry(gt_ros_topic.lstrip('/'), gt_gz_topic, 'nav_msgs/msg/Odometry', 'gz.msgs.Odometry', 'GZ_TO_ROS'),
    ]


# --------------------------------------------------------------------------- IO / CLI
def installed_model_sdf(model: str = MODEL_NAME) -> Path:
    """Path of the installed turtlebot3_gazebo model (needs a sourced ROS environment)."""
    from ament_index_python.packages import get_package_share_directory
    return (Path(get_package_share_directory('turtlebot3_gazebo')) / 'models'
            / f'turtlebot3_{model}' / 'model.sdf')


def write_trial_files(out_dir: str | Path, *, rtf: float = 1.0, engine: str = 'dart',
                      cmd_topic: str = 'cmd_vel_noisy', wheel_slip: float | None = None,
                      contact_slip: float | None = None, imu_noise_scale: float = 1.0,
                      base_model: str | Path | None = None) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base = Path(base_model) if base_model else installed_model_sdf()
    paths = {'world': out / 'world.sdf', 'model': out / 'model.sdf', 'bridge': out / 'bridge.yaml'}
    paths['world'].write_text(make_world_sdf(rtf=rtf, engine=engine))
    paths['model'].write_text(patch_model_sdf(
        base.read_text(), cmd_topic=cmd_topic, wheel_slip=wheel_slip,
        contact_slip=contact_slip, imu_noise_scale=imu_noise_scale))
    paths['bridge'].write_text(yaml.safe_dump(make_bridge_config(cmd_topic=cmd_topic),
                                              sort_keys=False))
    return paths


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--rtf', type=float, default=1.0)
    ap.add_argument('--engine', default='dart', choices=list(PHYSICS_ENGINES))
    ap.add_argument('--cmd-topic', default='cmd_vel_noisy')
    ap.add_argument('--wheel-slip', type=float, default=None)
    ap.add_argument('--contact-slip', type=float, default=None)
    ap.add_argument('--imu-noise-scale', type=float, default=1.0)
    ap.add_argument('--base-model', default=os.environ.get('ESKF_BASE_MODEL'))
    a = ap.parse_args(argv)
    paths = write_trial_files(a.out, rtf=a.rtf, engine=a.engine, cmd_topic=a.cmd_topic,
                              wheel_slip=a.wheel_slip, contact_slip=a.contact_slip,
                              imu_noise_scale=a.imu_noise_scale, base_model=a.base_model)
    for k, p in paths.items():
        print(f'{k}: {p}')


if __name__ == '__main__':
    main()
