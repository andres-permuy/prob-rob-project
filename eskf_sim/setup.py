from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'eskf_sim'


def share(subdir, pattern):
    return (os.path.join('share', package_name, subdir), glob(os.path.join(subdir, pattern)))


setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        share('launch', '*_launch.py'),
        share('worlds', '*.sdf'),
        share('config', '*.yaml'),
        share('trajectories', '*.yaml'),
        share('sweeps', '*.yaml'),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Howard Wang',
    maintainer_email='hw3214@columbia.edu',
    description='Simulation and experiment automation for the ESKF study',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'trajectory_player = eskf_sim.trajectory_player:main',
            'cmd_vel_noise_injector = eskf_sim.cmd_vel_noise_injector:main',
            'gt_relay = eskf_sim.gt_relay:main',
            'validate_bag = eskf_sim.validate_bag:main',
            'run_sweep = eskf_sim.run_sweep:main',  # run inside the eval venv (replay/scoring)
        ],
    },
)
