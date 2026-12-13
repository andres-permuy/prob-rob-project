# ESKF sensor-configuration study: implementation plan

EEME E6911 Probabilistic Robotics, final project. Andres Permuy, Howard Wang, Samwel Waweru.
Stack: Ubuntu 24.04 (distrobox), ROS 2 Jazzy, Gazebo Harmonic (gz sim), TurtleBot3 `waffle_pi`, Python/rclpy, colcon.

## Goal

Compare how well an error-state Kalman filter (ESKF) estimates the robot's pose with six sensor configurations, using Gazebo ground truth to score them. Ground truth is used only for scoring, never as a filter input. The robot drives fixed trajectories many times, and we sweep sensor noise and wheel slip. Everything runs from a single command.

| Config id | Process model | Measurements |
|---|---|---|
| `enc_cv` | constant velocity (random walk) | wheel encoders |
| `imu_cv` | constant velocity | gyro z, accel x |
| `encimu_cv` | constant velocity | encoders, gyro, accel |
| `enc_cmd` | Lab 4 cmd_vel lag model | encoders |
| `imu_cmd` | Lab 4 cmd_vel lag model | gyro, accel |
| `encimu_cmd` | Lab 4 cmd_vel lag model | encoders, gyro, accel |
| `odom` | baseline: the diff-drive plugin's `/odom` | (no covariance; left out of the NEES consistency check) |

These ids are used everywhere: YAML, file names, plot legends.

---

## 1. Design decisions

1. **All six configs run on the same recorded run.** The filters only read sensor data, so each Gazebo trial records one bag, and all six configs replay it offline. Every comparison between configs is therefore paired on the same run, and the plots can overlay all six paths.
2. **The ESKF core is plain Python with no ROS dependency.** A thin rclpy node runs it live for RViz demos. The results come from replaying the bags offline, which is deterministic and lets us retune the filter without re-running Gazebo.
3. **One framework for all six configs.** Every sensor is used as a measurement; none drives the prediction step. A config is just a process model plus a set of measurements.
4. **Physics settings and sensor noise are swept separately** (proposed by the sim agent and adopted):
   - Wheel slip, cmd_vel noise and the trajectory change the robot's actual motion, so each value needs a new Gazebo run.
   - Encoder noise and extra IMU noise don't change the motion. They are added offline at replay time with seeded noise models, so one run covers the whole noise axis. This also gives common random numbers across noise levels.
   - Gazebo's own IMU noise stays at `sensor_noise_scale=1` (realistic). Offline noise is added on top of it; the report must say so.
5. **Ground truth comes from Gazebo's `OdometryPublisher` system** through the bridge, published as `/tb3/ground_truth/odom`. The lab's `gz topic -e` text-parsing publisher is kept only as a fallback. It is slow, falls behind at real-time factor (RTF) above 1, and leaves orphan processes.
6. **The needed lab pieces are copied into this repo, with attribution.** Depending on `prob_rob_labs` would pull in the vision stack, and every reused piece needs changes anyway. Each copied file is listed in `THIRD_PARTY.md` (prob-rob-lab is MIT; ROBOTIS turtlebot3_gazebo is Apache-2.0).
7. **"Single launch file" in the proposal.** `ros2 launch eskf_sim sweep_launch.py sweep:=sweeps/main.yaml` runs the whole experiment. Inside, a runner starts each trial as its own `ros2 launch eskf_sim trial_launch.py` subprocess, because every slip value needs a fresh Gazebo with a re-patched robot model.
8. **Open-loop trajectories.** The same timed list of (v, ω) commands is sent every trial. The ground-truth path differs per trial because of slip and noise, but each trial is scored against its own ground truth. A closed-loop controller would put ground-truth-driven corrections into `/cmd_vel`, which the `*_cmd` configs use, so ground truth would leak into the filter.
9. **The evaluation runs without ROS** (pip packages `mcap` and `mcap-ros2-support`), so anyone can run the analysis on a Windows or Mac laptop.

---

## 2. Repo layout

```
prob-rob-project/
  README.md  THIRD_PARTY.md  docs/IMPLEMENTATION_PLAN.md
  eskf_odom/                    # ament_python: estimator
    eskf_odom/core/             # NO ROS imports
      state.py                  # index constants, wrap, boxplus, NominalState
      process_models.py         # ProcessModel ABC, ConstantVelocityModel, CmdLagModel
      measurement_models.py     # EncoderModel, GyroModel, AccelModel
      eskf.py                   # predict / update / _inject / _reset / reset_jacobian
      runner.py                 # EskfRunner: event loop (cmd, imu, joints), emits Estimate
      noise_models.py           # seeded encoder/IMU/cmd noise (shared by live injectors + replay)
      config.py                 # YAML -> dataclasses, --set key=val overrides
    eskf_odom/eskf_node.py      # live: 1 process, 6 runners, publishes /eskf/<cfg>/{odom,nis,bias}
    eskf_odom/replay_bag.py     # offline: bag -> runs/.../est_<cfg>.parquet
    config/eskf_configs.yaml
    test/
  eskf_sim/                     # ament_python: simulation + automation
    eskf_sim/{sdf_patch,world_patch,trajectory}.py     # pure, unit-tested
    eskf_sim/{trajectory_player,encoder_noise_injector,cmd_vel_noise_injector,gt_relay,gz_pose_publisher}.py
    eskf_sim/sweep/{run_sweep,procs,trial_id,validate_bag}.py
    launch/{sim_core,trial,sweep,demo}_launch.py
    worlds/eskf_empty.sdf  config/bridge_waffle_pi.yaml
    trajectories/*.yaml  sweeps/{smoke,pilot,main}.yaml  test/
  eval/                         # plain pip package (pyproject.toml), no ROS
    eskf_eval/{io_bag,se2,align,metrics,stats,style,plots}.py
    eskf_eval/{build_tables,make_report_figs}.py        # CLIs
    tests/
  report/                       # Overleaf export: figs/, tables/, .tex
```

No custom messages, so there is no ament_cmake package. Trajectory segment markers are published as JSON on `std_msgs/String` `/trajectory/status`.

---

## 3. Interfaces between the three parts

Agree on these before anyone writes code. They let the three of you work in parallel.

### 3.1 Trial directory (written by the sim runner, read by the others)
```
<output_root>/<sweep>/<traj>__slip0.06_cmd0.01_sns1__s1003-<hash8>/
  metadata.yaml        # params, seed + derived seeds, trajectory yaml + sha, git HEAD + dirty,
                       # ROS_DISTRO, gz version, achieved RTF, attempt, status
  world.sdf model.sdf  # the patched files actually used
  player_result.yaml   # status, segment start sim-times
  bag/                 # mcap
  DONE                 # written only after validate_bag passes
  est/<offline_grid_id>/est_<cfg>.parquet   # written by replay_bag
```

### 3.2 Recorded topics (all stamped in **sim time**; analysis always uses `header.stamp`, never the bag's receive time)
`/imu` (~200 Hz), `/joint_states` (raw, ~500 Hz), `/cmd_vel` (the intended command; the filter uses this one), `/cmd_vel_noisy`, `/odom`, `/tb3/ground_truth/odom`, `/tb3/ground_truth/pose`, `/clock`, `/tf_static`, `/trajectory/status`.

### 3.3 Estimator output: `est_<cfg>.parquet`
Columns: `t, x, y, theta, v, omega, a, b_g, b_a, Pxx, Pxy, Pxt, Pyy, Pyt, Ptt, nis, nis_dof, update_type`. `update_type` is one of `predict`, `encoders` or `imu`. The enabled IMU channels are fused as one stacked update.
- `t` is sim-time seconds.
- **Covariance convention:** the error state uses **additive world-frame** δp and additive δθ. The 3×3 `[x, y, θ]` block can therefore go straight into NEES, with no rotation.
- `odom.parquet` has the same columns with P set to NaN.

### 3.4 Evaluation tables
- `results/timeseries.parquet`: long format with params, config, estimate, ground truth, errors, `nees`, `nees_pos`, `nees_th`, `gt_valid`.
- `results/trials.parquet`: one row per (trial, config) with the scalar metrics plus `excluded` and `exclude_reason`.

---

## 4. Component A: the ESKF estimator (`eskf_odom`)

**Nominal state (8):** `[p_x, p_y, θ, v, ω, a, b_g, b_a]`.
**Error state (8):** `[δp(2), δθ, δv, δω, δa, δb_g, δb_a]`, all additive.
- `a` and `b_a` are added to the originally agreed state so the accelerometer has something to update. Without them IMU-only would be gyro-only, and v would be unobservable.

**Prediction:** midpoint integration, `θ_m = θ + ½ω·dt`, `p += v·dt·[cos θ_m, sin θ_m]`, `θ = wrap(θ + ω·dt)`. Use `max_dt = 5 ms` and subdivide longer steps.
- **CV:** `v += a·dt`. ω, a, b_g and b_a are random walks. `Q_d = L·diag(q_ω, q_a, q_bg, q_ba)·Lᵀ·dt`.
- **CMD (Lab 4 constants):**
  - G_v = 0.9965, G_ω = 1.0085, τ_v = 0.0367 s, τ_ω = 0.0212 s, α = 0.1^(dt/τ).
  - `v' = α_v·v + G_v(1−α_v)·u_v`, and likewise for ω.
  - `a' = k_v(G_v·u_v − v')` with `k_v = ln10/τ_v`.
  - Σ_u = diag(0.004449², 0.004392²).
  - Add small model-mismatch noise q_v, q_ω. Lab 4 had none, which made it overconfident.
  - Command timeout is 1.0 s in sim time, then u = 0.
- The Jacobians F and L are given in the planning notes. They are verified by finite differences (test 1).

**Measurements:** each is linear in the state, so `H_δx = H_x`.

| Sensor | h(x) | Noise σ (filter value) |
|---|---|---|
| Encoders `[ω_r, ω_l]`, by joint name | `[(v + Rω)/r, (v − Rω)/r]`, r = 0.033, R = 0.1435 | 0.1 rad/s (Lab 4); plus offline encoder noise |
| Gyro z | `ω + b_g` | from the SDF × scale, with a floor; used only if the msg covariance is > 0 |
| Accel x | `a + b_a` (optional lever-arm term −r_x·ω²) | from the SDF × scale, with a floor |

- **Never use the IMU orientation field.** Gazebo's is noise-free ground truth. The sim also disables it (`enable_orientation=false`).
- **Fairness in sweeps:** the filter's R is scaled from the same YAML value as the injected noise. Mismatched noise is its own, labeled experiment.

**Inject and reset:**
- Correction: `K = P·Hᵀ·S⁻¹` (via `solve`), Joseph-form covariance update, then symmetrize.
- Inject `x ← x ⊕ δx`, wrapping θ, then set δx = 0.
- Reset `P ← G·P·Gᵀ`, with `G = I` exactly in 2D (SO(2) is abelian). Keep `reset_jacobian()` as an explicit, tested step.
- Log NIS for every update.

**Timing:**
- No ApproximateTimeSynchronizer. Events are processed in timestamp order: `propagate_to(t)`, then the cmd zero-order hold or the measurement update.
- Each sensor has its own enable flag, plus an optional `rate_limit_hz`. Default 50 Hz for encoders, because errors under slip are time-correlated across samples.
- The live node and offline replay run the same `EskfRunner`. The live node adds a ~20 ms reorder buffer.

**Unit tests (pytest):**
1. Finite-difference check of F and H in both models.
2. Zero motion: P grows, stays symmetric PSD, and σ_θ² matches the closed form.
3. A straight line and a constant arc match the analytic path.
4. Inject/reset, including wrap across ±π.
5. Sequential updates equal a single stacked update.
6. Observability: b_g does not converge with gyro-only CV, and does with encoders + gyro.
7. Monte-Carlo NEES/NIS on synthetic data falls inside the χ² band for all six configs.
8. ROS covariance index layout (pose `[0,1,5]`; twist `0,5,30,35`).
9. The live path and the replay path give identical output.

---

## 5. Component B: simulation and automation (`eskf_sim`)

**`trial_launch.py`:**
- **Arguments:** `trajectory, seed, sensor_noise_scale, wheel_slip, cmd_noise, rtf, out_dir, headless, wall_timeout, live_eskf`.
- **Setup:** an OpaqueFunction writes the patched SDFs into `out_dir`.
- **World patch:**
  - `<real_time_factor>` from the `rtf` argument; keep `max_step_size = 0.002`.
  - A local ground plane, so nothing is fetched from Fuel at startup.
  - Remove the rendering `Sensors` system.
- **Model patch:**
  - Remove the camera and lidar (headless, and faster).
  - `enable_orientation=false` on the IMU.
  - Add the `OdometryPublisher` system (ground truth, ~100 Hz).
  - Add the WheelSlip system with the slip compliance value.
  - Point DiffDrive at `cmd_vel_noisy`.
- **Nodes, in order:**
  1. `gz sim -r -s --seed <seed>`, with `GZ_PARTITION=<trial_id>`.
  2. robot_state_publisher.
  3. `ros2 bag record -s mcap --use-sim-time`.
  4. Spawn the robot.
  5. Bridge, configured by our own explicit YAML.
  6. `gt_relay`, `cmd_vel_noise_injector`, and the optional live ESKF.
  7. `trajectory_player`.
- **Readiness gate**, inside the player:
  1. Wait for non-zero `/clock`.
  2. Wait for at least one message on `/imu`, `/joint_states` and ground truth.
  3. Wait until the recorder has subscribed.
  4. Wait `settle_s`, then publish the `start` event. Evaluation crops the data from this event.
- **Shutdown:** `OnProcessExit(player)` triggers Shutdown, which sends SIGINT so the mcap file is finalized cleanly. A wall-clock timeout triggers Shutdown with reason "timeout".
- **Seeds:** `SeedSequence(seed).spawn(3)` gives separate child seeds for the cmd noise, the encoder noise and a spare.

**Trajectories** are YAML lists of `(duration, v, w)` segments. Segments can nest with `repeat`, and turns can be given as `turn_deg`. Limits are checked against the waffle_pi: v ≤ 0.26 m/s, ω ≤ 1.82 rad/s.
- Library: `straight`, `square_1m`, `figure8`, `lab4_70s` (the exact Lab 4 pattern), `spin_heavy`, `stop_and_go`.

**Fixes to the lab's `cmd_vel_noise_injector`:**
- Seed the RNG.
- `min(v, 0.5)` only clips positive commands; use a symmetric clip instead.
- Make jitter while stopped a parameter.
- Optionally use correlated (Ornstein–Uhlenbeck, OU) noise, so the effective noise doesn't depend on the publish rate.

**Encoder noise:** `ω̃ = g_i·ω + b_i + N(0, σ)`, with an optional quantization to 4096 ticks/rev. It is implemented once in `core/noise_models.py`.
- Applied **offline at replay time** for the sweeps.
- The live `encoder_noise_injector` uses the same code, for demos only.

**`run_sweep`:**
- **Inputs:** a sweep YAML (`trajectories`, `seeds{base,count}`, `grid{wheel_slip,cmd_noise}`, `fixed{rtf,...}`, `offline_grid{enc_noise,imu_noise_scale}`, `execution{timeout_factor,retries,parallel,post_trial: replay}`).
- **Isolation:** one process group per trial, with `ROS_DOMAIN_ID = base + worker` and `GZ_PARTITION`.
- **Teardown:** SIGINT, then SIGTERM, then SIGKILL, then a psutil sweep for leftover `gz` processes. Before the next trial, assert that no `gz sim` is still running.
- **Validation:** `validate_bag` checks topic rates (±5%), that ground-truth gaps are under 0.1 s, and that the start marker is present. Only then is `DONE` written.
- **Retry and resume:** a failed attempt is renamed to `attempt_k_failed/` and retried. On resume, trials with `DONE` and a matching param hash are skipped.
- **Log and dry run:** results are appended to `manifest.jsonl`; `--dry-run` prints the runtime estimate.

---

## 6. Component C: evaluation and statistics (`eval/`)

**Alignment:**
1. Use `header.stamp` only. Drop ground-truth samples with duplicate or non-monotonic stamps, or with spikes in the gap between stamps.
2. **Latency check:** cross-correlate the ground-truth yaw rate against the IMU gyro over ±300 ms. Shift ground truth if the lag is over 5 ms, and log the lag.
3. **Interpolate ground truth to the estimate stamps:** linear for x and y; for yaw, `θ0 + α·wrap(θ1 − θ0)`. Mark `gt_valid=False` when the gap is over 0.1 s.
4. **Anchor at the motion start:** `T_gt_rel = T_gt(t0)⁻¹·T_gt(t)`, with t0 = the `start` event. Flag the trial if the initial offset is over 5 cm or 2°.
5. Leave the first 0.5 s out of NEES, because P ≈ 0 there.

**Metrics:**

**Accuracy**
- **ATE RMSE, without alignment, anchored at the start (primary).** Umeyama alignment would hide exactly the heading drift we want to measure. SE(2)-aligned ATE goes in an appendix.
- **Final drift**, in meters and as a percentage of the ground-truth path length.
- **Heading error:** RMSE and final value, wrapped, in degrees.
- **RPE** over 0.5, 1 and 2 m windows, and over a 5 s window.

**Consistency**
- **NEES** (3 DOF), split into position (2) and heading (1) parts.
- **% of time inside the χ²₃ band** [0.216, 9.35].
- **ANEES(t)** across the N trials, with band `χ²_{3N}/N`. For N = 20 that is [2.02, 4.17]. Never average NEES over time, because successive samples are autocorrelated.
- **% of time inside ±3σ**, and **ρ(t)** = (RMS error)/(RMS reported σ), where ρ ≈ 1 means consistent.

**Statistics:**
- **Sample size:** a 5-seed pilot first, to estimate the variance of the paired differences. Then **N = 20 seeds at the nominal point and N = 10 per sweep point**, with the same seeds across sweep values.
  - Why: the Wilcoxon test needs n ≥ 10 to pass a Holm threshold of 0.05/7. To detect a medium-to-large effect (paired effect size d_z = 0.8) with 80% power you need about 22.
- **Summaries:** median and mean with a 95% BCa bootstrap CI, resampling whole trials only.
- **Tests:**
  - A Friedman omnibus test across the six configs.
  - **7 planned paired Wilcoxon tests, with Holm correction:**
    - with vs. without cmd_vel, for each of the 3 sensor sets
    - `encimu` vs. `enc`, and `encimu` vs. `imu`, at each process model (4)
  - Each config vs. `odom` forms a separate test family.
- **Effect sizes:** median paired log-ratio (% change) with a CI, and the rank-biserial r.

**Exclusion rule (set before looking at any results)**
- **Exclude a trial when:**
  - the robot flipped (|roll| or |pitch| > 0.2 rad);
  - it got stuck (path length under 80% of nominal, or speed under 1 cm/s for more than 3 s while commanded to move);
  - ground-truth coverage is under 95%;
  - a topic's rate is under 90% of expected;
  - the initial offset is over the threshold.
- **How to apply it:** exclude the trial for **all** configs, so the comparisons stay paired, and replace it with a new seed. Report the counts.
- **High slip:** being stuck is a real outcome there, so report it separately instead of replacing it.

**Figures** (palette: encoders blue, IMU orange, both green; solid = cmd, dashed = cv; ground truth black; `/odom` gray dotted; 6.5 in wide, PDF + PNG, for `\figph`):
- **F1:** trajectory overlay, using the trial with the median ATE for `encimu_cmd`.
- **F2:** error vs. time with ±3σ bands, one trial (3×6 grid).
- **F3:** Monte-Carlo spaghetti plot: actual error spread vs. the reported σ.
- **F4:** ANEES(t) with the χ² band.
- **F5:** paired box/strip plot of ATE per config.
- **F6:** forest plot of the 7 planned comparisons.
- **F7/F7b:** sensitivity of ATE and ANEES to slip, cmd noise, encoder noise and IMU noise.
- **F8:** RPE vs. window length.
- **Tables:** T1 metrics per config, T2 pairwise tests, T3 exclusions. Generated with `to_latex` using booktabs.

**Tests (synthetic, no ROS):**
- SE(2) wrap and interpolation, including 3.1 → −3.1 giving ±π.
- An analytic ATE, drift and RPE case.
- NEES of correctly calibrated Gaussian errors averages 3 ± 0.1, and reporting 4P gives 0.75.
- ANEES bounds match `scipy.stats.chi2`.
- The latency estimator recovers a 40 ms shift.
- An mcap write/read round trip.

---

## 6b. Review corrections (rev 1, checked against the installed TB3 model and Gazebo Harmonic 8.15)

Where these conflict with the sections above, these win.

1. **The IMU sits at the robot origin, so there is no lever arm.** In `turtlebot3_waffle_pi/model.sdf`, `imu_link` has no `<pose>`. The `-0.032 0 0.068` offset is on `imu_joint`, and a joint pose does not move its child link. Gazebo therefore simulates the IMU at the model origin, on the wheel axle. The accel lever-arm term defaults to 0. M1 confirms this: while spinning in place, accel x and y should show no centripetal component.
2. **Offline noise must add up to the right total.** Gazebo already adds gyro σ = 2e-4 and accel σ = 1.7e-2.
   - For an IMU noise scale s ≥ 1, the replay adds σ_add = σ_gz·√(s²−1), so the total is s·σ_gz.
   - The filter's R uses that total.
   - Gazebo's encoders are noise-free, so the filter's encoder σ = max(injected σ, floor). The floor comes from 4096-tick quantization at 50 Hz: a resolution of 0.077 rad/s, which is a standard deviation of about 0.022 rad/s. The filter is never infinitely confident.
3. **The filter starts at the same t0 as the ground-truth anchor.** Replay starts each runner at the `start` event with zero pose and v = ω = 0, a valid prior because the robot is parked. Samples before t0 are only used for an optional gyro-bias calibration, applied the same way to every config that uses a gyro.
4. **The CMD model may not match DiffDrive's acceleration limit.** DiffDrive has `max_linear_acceleration = 1.0` m/s², which caps acceleration at a constant rate, while the Lab 4 lag model assumes an exponential approach. M1 compares a velocity step against the lag model. If they differ, add a saturation step `|a| ≤ 1.0` to `CmdLagModel`. Note that there is no angular-acceleration limit.
5. **The IMU orientation field is simply never read**, rather than patched out of the SDF, because `enable_orientation` support depends on the SDF version.
6. **The physics engine is not ODE.** `<physics type='ode'>` does not choose the engine in gz-sim, so the default is DART. M1 tests whether WheelSlip actually changes anything.
7. **The runner sets `GZ_PARTITION` in the environment of the whole trial subprocess.** That way `gz sim`, `create` and `parameter_bridge` all inherit it, not just the server.
8. **`eskf_odom` has to install with plain pip, without ROS** (its `setup.py` is plain setuptools, and `core/` and `replay_bag` import no rclpy), so replay and evaluation run on any laptop.

**Verified from the installed model:**
- IMU: 200 Hz, gyro σ = 2e-4 rad/s, accel σ = 1.7e-2 m/s².
- Wheels: radius 0.033 m, separation 0.287 m.
- DiffDrive: odom at 30 Hz; base_footprint is the model origin, on the wheel axle.
- JointStatePublisher: no rate set, so it publishes every physics step (500 Hz at 2 ms).
- Gazebo Harmonic 8.15 includes the odometry-publisher, wheel-slip, IMU and joint-state-publisher systems.

## 6c. Phase 0 corrections (rev 2, from M1; details in [phase0_findings.md](phase0_findings.md))

Where these conflict with §4–§6b, these win.

1. **CMD model, linear part.** Use an acceleration-limited tracker, `v' = v + clip(G_v·u_v − v, ±a_max·dt)`, with `a_max = 1.0` m/s² and `G_v = 1.0`. `a` follows the ramp. The angular part keeps the Lab 4 lag (G_ω = 1.0085, τ_ω = 0.0212 s). The Lab 4 linear lag was 5× too fast for DiffDrive. Decided with the user on 2026-12-12.
2. **Physics engine:** DART only (Bullet-featherstone breaks turning). The slip grid is widened to about `[0, 0.12, 0.25, 0.5, 1.0]`, confirmed in the pilot.
3. **Sim speed:** trials run at RTF 3, with 3–4 in parallel. At RTF ≥ 10, messages are dropped and command timing is distorted.
4. **Ground truth:** OdometryPublisher at 100 Hz with zero latency. Evaluate on its **pose only**; its twist reads 2.2% low on arcs.
7. **M3 trial pipeline, verified.**
   - **Recording:** bags use the `zstd_fast` mcap preset: 4.6 MB per 50 s trial, indexed. (`fastwrite` gave 16 MB with no index.)
   - **Speed:** a `square_1m` trial at RTF 3 takes about 20 s wall time and exits cleanly with no leftover `gz` processes.
   - **Validation:** every rate is within 0.1% of nominal.
   - **Reproducibility:** the same seed gives an identical `cmd_vel_noisy` sequence.
   - **Parked phase:** the player's `settle_s` (3 s, parked, before `start`) is the window for the optional IMU calibration.
   - **No jitter while parked:** the cmd noise injector adds no noise to an exact zero command.
6. **Finding from M2: IMU-only is limited by linearization.** On synthetic data drawn from the filter's own model, every config is consistent. The exception is `imu_cv` with a `b_a` prior of 0.1: its ANEES grows from 4.5 to 27 over 2–4 s.
   - **Cause:** the velocity error grows, and the second-order δv·δθ terms that any EKF/ESKF ignores become as large as the linear ones.
   - **Check:** with a prior of 0.01 it is consistent through 4 s.
   - **Response:** optional static IMU calibration (`init.{gyro,accel}_bias_calibration`) from the parked window before the start event, applied identically to every IMU config. It is off by default; **decide in M5**. Report the effect either way.
5. **IMU:** at rest, accel x has a +0.055 m/s² tilt bias, which `b_a` must absorb. There is no lever arm. The real accel noise (0.034 m/s² in x) is larger than the SDF value, so the floor stays at 0.05 m/s².
8. **M4 replay and evaluation, verified on the M3 trial** (`square_1m`, slip 0.12, cmd noise 0.01, seed 1).
   - **Speed:** replaying all six configs takes 2.3 s per trial and noise setting, with no late events. Output goes to `est/<grid>/est_<cfg>.parquet` plus `replay.yaml`; evaluation writes `metrics.csv` and `fig/F1`, `fig/F2`.
   - **Accuracy:** with the untuned defaults, final drift is 0.77–0.81% for the CV configs with encoders, against 0.85% for `/odom`. The CMD configs drift 1.3–1.65%. `imu_cv` diverges to about 25 m, which is expected: nothing observes `v`, the +0.055 m/s² tilt bias integrates twice, and the filter's σ (23 m) admits it.
   - **Consistency:** every config is overconfident. NIS/dof is 15–104, ANEES for the CV configs with encoders is 88–223, and ANEES for the CMD configs is 840–1270.
   - **Diagnosis, the M5 tuning target:** the gyro-bias state absorbs the error from the other ω source. `encimu_cv` drives `b_g` to −0.0011 rad/s while the true bias is about 0, and 0.0011 × 44 s = 2.8°, exactly its heading drift. Meanwhile `imu_cv`, with the gyro alone, has 0.04° heading RMSE. The same happens in the CMD configs (b_g −0.002) and in `b_a` (−0.22 for `encimu_cmd`).
   - **Levers for M5:**
     - Inflate the encoder R to cover slip, on NIS evidence.
     - Raise `q_ω` and `q_v` in CMD.
     - Tighten the `b_g` prior through static calibration.
9. **M5 decisions (with the user, 2026-12-12).**
   - **Tuning is shared by component.** Each sensor's R is tuned once and used by every config that has that sensor. Each process model's Q is tuned once per model (CV or CMD) and shared across sensor sets.
   - **Tuning data is separate.** Tuning uses dedicated runs whose seeds are never reused in the reported results.
   - **Static IMU calibration is on** for all IMU configs, using the 3 s parked window. The nominal set is also replayed with it off, as an ablation.
10. **M5 noise values: measured, not tuned.** Decided 2026-12-12; the user delegated the call. Evidence is in `~/eskf_runs/tuning/tuning_*.yaml` and `eval/scripts/measure_noise.py`.
   - **Why consistency-only tuning fails here.** Minimising NEES and NIS has a degenerate optimum: make the model carry no information, and the error bars become honest but useless. Each successive search ran into it:
     - the gyro-bias walk went to 0.135 rad/s/√s, so the gyro no longer constrains heading;
     - the CMD `q_ω` went to 2270, discarding the command turn rate;
     - the CMD `q_v` went to 227, discarding the command speed; imu_cmd ATE then rose from 0.034 to 0.061 m;
     - the CV `q_ω` went to 2.3e5, against a measured 0.016, so it covers slip heading drift rather than turn-rate change.
     
     Adding an accuracy term (weight 1) did not change that path.
   - **Primary set, all measured against ground truth on the tuning sweep only** (moving window, tuning seeds only):
     - **R** = residual std while moving:
       - gyro 0.0026 rad/s (white, mean about 1e-5);
       - accel 1.2 m/s² (contact vibration, white);
       - encoders 0.185 rad/s (0.174 std plus a +0.064 slip bias, correlated over 20 ms to 0.3 s).
     - **Q** = one-step model-vs-truth mismatch, Var(e)/τ at the 20 ms encoder interval:
       - CV: `q_ω` 0.016, `q_a` 1.0;
       - CMD: `q_v` 0.0019, `q_ω` 0.028.
     - **Bias walks:** 1e-5 for the gyro (Gazebo's bias is constant), 1e-3 for the accelerometer.
   - **Result on the tuning sweep:**
     - NIS/dof is 1.2–1.9 for every sensor, so the sensor models are right.
     - Pose ANEES is 37–221, so pose is overconfident. This is the signature of time-correlated, unobservable error: wheel slip drifts heading and distance, and no white-noise R or Q represents it. That is a reportable finding (plan §10), not a tuning failure.
   - **Two more measured values, both found in the pilot.** On the tuning sweep together they cut CMD ATE by 18–44 % and heading error by 2–3×; encimu_cmd becomes the most accurate config.
     - **Calibrated gyro-bias std:** 2e-5 rad/s, from 2e-4/√400 = 1e-5 with a 2× margin. The earlier guess, 5e-4, let `b_g` absorb model–sensor disagreement and cost 0.5–1.6° of heading. With 2e-5, encimu_cv heading RMSE drops from 0.45° to 0.05°.
     - **CMD gains** from steady-state least squares on the tuning sweep: `G_v` 0.982 and `G_ω` 0.997. The robot really is 1.8 % slower than commanded: its effective rolling radius is smaller, which matches the +0.064 rad/s encoder bias. The Lab 4 `G_ω` of 1.0085 over-predicted the turn rate by 1.2 %, which is about 2° of drift per run.
     - The encoder model keeps the nominal wheel radius as designed, so rolling-radius and slip effects stay in the study.
   - **Secondary set, `constuned`, replayed on every trial:** Q tuned for consistency on the final model (fitted gains, calibrated-bias std 2e-5), with the same R and bias walks.
     - **Values:** `cv.q_ω` 3.63e4, `cv.q_a` 4.2, `cmd.q_v` 3.59e-3 (close to the measured 1.9e-3), `cmd.q_ω` 6.35e4.
     - **On the tuning sweep:** ANEES is 2.9–6.7 for every config, with ATE equal or better (encimu_cmd 0.018 m against 0.019 m). But the turn-rate q is still degenerate: a large `q_ω` lets the encoders' slip-biased ω through, and encimu heading worsens from 0.05° to 0.35°.
     - **Reporting:** the report shows both sets, as §10 anticipated ("report both the honest and the tuned settings").
11. **M6 main sweep and a reference-point finding** (2026-12-12; results in `docs/RESULTS.md`).
   - **Sweep:** 240 trials (`main.yaml` + `main_nominal_extra.yaml`), 0 failed, 0 stuck. The 105 pilot trials were reused as seeds 1000–1004, since they have the same parameter hashes. Their pilot-era offline grids (`enc0.05_imu1`, `enc0_imu4`) were deleted before scoring.
   - **Two figures were added beyond the plan:** S8 (command noise) and S9 (lever arm).
   - **Lever arm:** the IMU-aided filters' position error oscillates with heading in every trial. A constant body-frame offset between the ground-truth frame and the robot's effective turning point explains it; Phase 0 #4 saw the same as a 0.9 cm spin circle.
     - `eval/scripts/lever_arm.py` calibrates one d on the tuning sweep only: d = (−0.25, −1.11) cm. It applies that d to every main trial and config, as an evaluation-only change of reference point.
     - Effect: encimu_cmd nominal ATE drops from 1.93 to 0.78 cm and ANEES from 91 to 17. Encoder-only and `/odom` do not improve, because heading drift dominates their error.
     - The SDF wheel geometry is symmetric, so the cause is a contact or caster effect, not a frame definition.
     - Primary metrics stay at `base_footprint`, as pre-registered. The lever-removed metrics are a sensitivity analysis, pending a team decision.

## 7. Phase 0: check before writing the sweep code

These came up in planning as unverified. Each could invalidate later work, so check them first in the distrobox:

1. **Installed `turtlebot3_gazebo/models/turtlebot3_waffle_pi/model.sdf`:** the IMU noise values and pose (the gyro ≈ 2e-4 and accel ≈ 1.7e-2 figures in the planning notes were from memory), the DiffDrive topic names, the wheel link names, and whether the IMU has an orientation output.
2. **Wheel slip actually works in Harmonic.** The default physics engine is DART, which probably ignores the ODE `slip1/slip2` settings. Run `spin_heavy` at slip 0 vs. 0.12 and confirm that the `/odom` vs. ground-truth drift diverges. If it doesn't, swap to `--physics-engine gz-physics-bullet-featherstone-plugin` or rely only on WheelSlip.
3. **OdometryPublisher bridge works:** `/tb3/ground_truth/odom` arrives with sim stamps at ~100 Hz.
4. **Reference point:** spin in place for 10 s. The ground-truth position should stay fixed. Also check whether Lab 6's constant ~8.6 cm x-offset at rest reappears.
5. **Accelerometer axes and gravity sign** in the `/imu` message, and how much tilt leaks into `a_x` when the robot starts and stops.
6. **Achievable RTF** with headless Gazebo (try 1, 3, and 0 = as fast as possible) without dropped messages in the bag.

---

## 8. Milestones

Development and the simulation runs happen in **WSL Ubuntu 24.04** (ROS 2 Jazzy and Gazebo Harmonic 8.15 are installed there). The colcon workspace `~/eskf_ws/src/prob-rob-project` is a symlink to this repo.

| # | Milestone | Exit criterion |
|---|---|---|
| M0 | Foundation: repo skeleton (`eskf_odom`, `eskf_sim`, `eval`), shared contracts (config ids, parquet schema, trial-dir layout), `THIRD_PARTY.md`, WSL colcon workspace | `colcon build` succeeds; contracts test passes |
| M1 | Phase 0 simulation checks (headless, in WSL): patched world and model, topic rates, OdometryPublisher ground truth, wheel slip effect, IMU axes and lever arm, reference point, CMD lag vs accel limit, achievable RTF | `docs/phase0_findings.md` answers every §7 / §6b item; the plan is amended if needed |
| M2 | ESKF core plus the 9 unit tests (no ROS) | `pytest eskf_odom` is all green, including the finite-difference Jacobian and Monte-Carlo NEES tests |
| M3 | One trial end to end: `trial_launch`, trajectory player, cmd noise fix, ground-truth relay, bag recording, `validate_bag` | one trial directory containing a valid mcap and `DONE` |
| M4 | Replay plus evaluation on one trial: `replay_bag`, `io_bag`, `align`, `metrics` | 6 `est_*.parquet` files; F1 (overlay) and F2 (error ±3σ) for that trial |
| M5 | Batch runner, pilot (5 seeds) and tuning on a separate tuning bag | the pilot completes unattended; noise values frozen; N confirmed |
| M6 | Main sweep, statistics, all figures and tables | `make_report_figs` regenerates F1–F8 and T1–T3 from `runs/` |
| M7 | Demo and docs: live RViz demo launch, README run instructions, report hand-off | a teammate can reproduce one trial from the README |

**Runtime estimate:** 3 trajectories × 8 physics points × 10 seeds is 240 trials of about 70 s each. That is about 3 h at RTF 3, or about 1.5 h with two in parallel. Bags total 1–2 GB. Offline replay adds minutes.

## 9. Suggested work split (three parallel tracks, matching §4–§6)

- **Track A, ESKF (`eskf_odom`):** core, tests, live node, `replay_bag`, filter tuning.
- **Track B, simulation and automation (`eskf_sim`):** Phase 0 checks 1–3 and 6, SDF/world patching, trial launch, player, injectors, `run_sweep`, `validate_bag`.
- **Track C, evaluation (`eval/`):** Phase 0 checks 4–5, alignment, metrics, statistics, figures, report tables.

**How the tracks connect:**
- Each track develops against the §3 contracts. Track C can start immediately using synthetic parquet and mcap files.
- Track B's first recorded bag (M1) is the first point where all three tracks have to work together.
- Everyone reviews the 6-config YAML and the exclusion rule **before** the main sweep.

## 10. Main risks

- **Gyro bias in `imu_cv`:** it can't be estimated, because the gyro only sees ω + b_g. Give it an honest prior. A static calibration window, if used, must be identical for every config.
- **Accelerometer tilt:** 1° of pitch leaks about 0.17 m/s² of gravity into the reading, which is larger than the robot's actual accelerations. Use a generous `b_a` and a measurement-noise floor.
- **IMU-only position drift** is expected: double integration gives roughly cubic covariance growth. Present this as a result, not a bug.
- **Wheel slip biases the encoders**, so the encoder configs should become overconfident (ANEES above the band). This is a finding. Expose `enc` noise inflation and rate limiting as parameters, and report both the honest and the tuned settings.
- **Ground-truth latency and dropped messages at high RTF:** handled by the latency check and topic-rate validation; cap RTF around 3–4.
- **Leaked `gz` processes between trials:** handled by process-group teardown and the assertion before each trial.
- **Determinism:** Gazebo runs are statistically reproducible but not bit-identical (timing jitter between nodes and the physics). Offline replay is bit-identical.
