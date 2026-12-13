# prob-rob-project
Final Project for EEME E6911: Probabilistic Robotics

This project compares how well a 2D **error-state Kalman filter (ESKF)** estimates the TurtleBot3's position under six sensor configurations:

- wheel encoders, IMU, or both,
- each with and without `cmd_vel` used in the prediction step.

Each configuration is scored against Gazebo ground truth, using repeated runs of fixed trajectories, while sweeping sensor noise and wheel slip.

This repo holds several ROS 2 packages, not just one. See [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) for the design and milestones, [docs/STATUS.md](docs/STATUS.md) for where we are, and **[docs/RESULTS.md](docs/RESULTS.md) for the main results**.

| Path | Contents |
|---|---|
| [`eskf_odom/`](eskf_odom/) | ESKF estimator (ament_python). `eskf_odom.core` and `eskf_odom.contracts` don't need ROS. |
| [`eskf_sim/`](eskf_sim/) | Gazebo trial launch, trajectory player, noise injectors, sweep runner (ament_python) |
| [`eval/`](eval/) | Metrics, statistics and report figures. A plain pip package with no ROS dependency. |
| [`docs/`](docs/) | Plan, Phase 0 findings, status, results (figures in `docs/results/main/`) |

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

Offline evaluation needs a venv with `--system-site-packages` (so it keeps ROS's numpy 1.26), using the pins in [`eval/requirements-wsl.txt`](eval/requirements-wsl.txt):
```bash
python3 -m venv --system-site-packages ~/eskf_venv && source ~/eskf_venv/bin/activate
pip install -r eval/requirements-wsl.txt
pip install --no-deps -e eskf_odom -e eval
```

Tests (with the workspace and the venv both sourced):
```bash
cd ~/eskf_ws/src/prob-rob-project
python3 -m pytest -q eskf_sim/test eskf_odom/test eval/tests
```

Run one trial, replay it, and score it:
```bash
ros2 launch eskf_sim trial_launch.py out_dir:=$HOME/eskf_runs/demo trajectory:=square_1m seed:=1 wheel_slip:=0.12 cmd_noise:=0.01
python -m eskf_odom.replay_bag $HOME/eskf_runs/demo [--enc-std 0.05 --imu-noise-scale 2]
python -m eskf_eval.trial $HOME/eskf_runs/demo [--grid enc0.05_imu2]
```
