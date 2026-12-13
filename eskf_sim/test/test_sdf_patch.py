"""Unit tests for eskf_sim.sdf_patch (no ROS / Gazebo needed)."""
import xml.etree.ElementTree as ET

import pytest

from eskf_sim import sdf_patch as sp

# Minimal stand-in with the structure of turtlebot3_waffle_pi/model.sdf.
MODEL = """<?xml version="1.0" ?>
<sdf version="1.8"><model name="turtlebot3_waffle_pi">
  <link name="base_footprint"/>
  <link name="imu_link"><sensor name="tb3_imu" type="imu"><imu>
    <angular_velocity><z><noise type="gaussian"><stddev>2e-4</stddev></noise></z></angular_velocity>
    <linear_acceleration><x><noise type="gaussian"><stddev>1.7e-2</stddev></noise></x></linear_acceleration>
  </imu></sensor></link>
  <link name="base_scan"><sensor name="lds" type="gpu_lidar"/></link>
  <link name="camera_rgb_frame"><sensor name="camera" type="camera"/></link>
  <link name="wheel_left_link"><collision name="c"><surface><friction><ode>
    <slip1>0.0</slip1><slip2>0.0</slip2></ode></friction></surface></collision></link>
  <link name="wheel_right_link"/>
  <plugin filename="gz-sim-diff-drive-system" name="gz::sim::systems::DiffDrive">
    <wheel_radius>0.033</wheel_radius><topic>cmd_vel</topic></plugin>
</model></sdf>"""


def _model(text):
    return ET.fromstring(text.split('?>', 1)[1]).find('model')


def test_strips_rendering_sensors_keeps_imu():
    m = _model(sp.patch_model_sdf(MODEL))
    types = [s.get('type') for s in m.iter('sensor')]
    assert types == ['imu']


def test_diffdrive_topic_and_ground_truth_plugin():
    m = _model(sp.patch_model_sdf(MODEL, cmd_topic='cmd_vel_noisy'))
    plugins = {p.get('name'): p for p in m.findall('plugin')}
    assert plugins['gz::sim::systems::DiffDrive'].findtext('topic') == 'cmd_vel_noisy'
    op = plugins['gz::sim::systems::OdometryPublisher']
    assert op.findtext('odom_topic') == sp.GT_GZ_TOPIC
    assert op.findtext('odom_frame') == 'world'
    assert op.findtext('dimensions') == '3'


def test_wheel_slip_plugin_optional_and_idempotent():
    m = _model(sp.patch_model_sdf(MODEL))
    assert not [p for p in m.findall('plugin') if 'WheelSlip' in p.get('name')]
    once = sp.patch_model_sdf(MODEL, wheel_slip=0.12)
    twice = sp.patch_model_sdf(once, wheel_slip=0.12)
    ws = [p for p in _model(twice).findall('plugin') if 'WheelSlip' in p.get('name')]
    assert len(ws) == 1
    wheels = ws[0].findall('wheel')
    assert {w.get('link_name') for w in wheels} == {'wheel_left_link', 'wheel_right_link'}
    assert all(w.findtext('slip_compliance_longitudinal') == '0.12' for w in wheels)
    assert all(w.findtext('wheel_radius') == '0.033' for w in wheels)


def test_imu_noise_scale():
    m = _model(sp.patch_model_sdf(MODEL, imu_noise_scale=2.0))
    assert sorted(float(s.text) for s in m.iter('stddev')) == pytest.approx([4e-4, 3.4e-2])


def test_contact_slip():
    m = _model(sp.patch_model_sdf(MODEL, contact_slip=0.01))
    assert m.find('link[@name="wheel_left_link"]').findtext('.//slip1') == '0.01'


def test_world_engine_and_rtf():
    w = ET.fromstring(sp.make_world_sdf(rtf=3, engine='bullet-featherstone').split('?>', 1)[1])
    assert w.findtext('.//real_time_factor') == '3'
    assert 'bullet-featherstone' in w.find('.//plugin[@name="gz::sim::systems::Physics"]/engine/filename').text
    assert not [p for p in w.iter('plugin') if 'Sensors' in p.get('name')]
    d = ET.fromstring(sp.make_world_sdf().split('?>', 1)[1])
    assert d.find('.//plugin[@name="gz::sim::systems::Physics"]/engine') is None
    with pytest.raises(ValueError):
        sp.make_world_sdf(engine='ode')


def test_bridge_config():
    cfg = sp.make_bridge_config(cmd_topic='cmd_vel')
    by_ros = {e['ros_topic_name']: e for e in cfg}
    assert by_ros['cmd_vel']['direction'] == 'ROS_TO_GZ'
    assert by_ros['tb3/ground_truth/odom']['gz_topic_name'] == sp.GT_GZ_TOPIC
    assert 'scan' not in by_ros and 'camera/camera_info' not in by_ros
