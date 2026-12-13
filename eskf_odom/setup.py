"""eskf_odom: builds with colcon (ament_python) and also installs with plain pip, without ROS.

The core, contracts and replay modules must not import rclpy, so the offline replay
and the evaluation run on any laptop (plan §6b.8).
"""
from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'eskf_odom'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    package_data={package_name: []},
    install_requires=['setuptools', 'numpy', 'pyyaml'],
    zip_safe=True,
    maintainer='Howard Wang',
    maintainer_email='hw3214@columbia.edu',
    description='2D error-state Kalman filter odometry for the TurtleBot3',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            # Added in later milestones:
            #   'eskf_node = eskf_odom.eskf_node:main',     (M3/M7, live)
            #   'replay_bag = eskf_odom.replay_bag:main',   (M4, offline)
        ],
    },
)
