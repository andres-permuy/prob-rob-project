# Third-party code

Some files in this repo are copied from, or based on, the projects below. Each such file states its origin in its header comment.

| Source | License | Used for |
|---|---|---|
| [prob-rob-lab](https://github.com/andres-permuy/prob-rob-lab), building on [ihadzic/prob_rob_labs_ros_2](https://github.com/ihadzic/prob_rob_labs_ros_2) | MIT | SDF noise/slip patching, ground-truth pose publisher, cmd_vel noise injector, Lab 4 EKF constants |
| [ROBOTIS turtlebot3_simulations](https://github.com/ROBOTIS-GIT/turtlebot3_simulations) (`turtlebot3_gazebo`) | Apache-2.0 | robot model and bridge configuration (patched at launch time, not copied) |

## Derived files

The list below is updated as files are added.

| File in this repo | Derived from |
|---|---|
| `eskf_sim/eskf_sim/sdf_patch.py` | prob-rob-lab `prob_rob_labs/launch/spawn_turtlebot3_noisy_launch.py` (SDF noise / WheelSlip patching) |
| `eskf_odom/eskf_odom/core/process_models.py`, `measurement_models.py` | prob-rob-lab `prob_rob_labs/src/lab4_odom/ekf_odom.py` (Lab 4 angular lag model, Σ_u, encoder measurement matrix) |
| `eskf_sim/eskf_sim/cmd_vel_noise_injector.py`, `command_noise.py` | prob-rob-lab `prob_rob_labs/src/cmd_vel_noise_injector/cmd_vel_noise_injector.py` (seeded; symmetric clip; no jitter when parked) |
| `eskf_sim/eskf_sim/trajectory.py`, `trajectory_player.py`, `trajectories/lab4_70s.yaml` | prob-rob-lab `submission/lab4_Odometry/assignment7/drive_pattern.py` (sim-time segment table) |
| `eskf_sim/scripts/phase0/phase0_probe.py` | prob-rob-lab `submission/lab4_Odometry/assignment7/drive_pattern.py` (sim-time segment driver) |
