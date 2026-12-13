# prob-rob-project
Final Project for EEME E6911: Probabilistic Robotics

This project compares how well a 2D **error-state Kalman filter (ESKF)** estimates the TurtleBot3's position under six sensor configurations:

- wheel encoders, IMU, or both,
- each with and without `cmd_vel` used in the prediction step.

Each configuration is scored against Gazebo ground truth, using repeated runs of fixed trajectories, while sweeping sensor noise and wheel slip.

This repo holds several ROS 2 packages, not just one. See [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) for the design and milestones.

| Path | Contents |
|---|---|
| [`eskf_odom/`](eskf_odom/) | ESKF estimator (ament_python). `eskf_odom.core` and `eskf_odom.contracts` don't need ROS. |
| [`eskf_sim/`](eskf_sim/) | Gazebo trial launch, trajectory player, noise injectors, sweep runner (ament_python) |
| [`eval/`](eval/) | Metrics, statistics and report figures. A plain pip package with no ROS dependency. |
| [`docs/`](docs/) | Plan and Phase 0 findings |

## Environment
Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic, `TURTLEBOT3_MODEL=waffle_pi`. A WSL2 Ubuntu 24.04 install works too.

```bash
mkdir -p ~/eskf_ws/src
ln -s /path/to/prob-rob-project ~/eskf_ws/src/prob-rob-project
cd ~/eskf_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
```

Tests:
```bash
cd ~/eskf_ws/src/prob-rob-project
python3 -m pytest eskf_odom/test -q
```
