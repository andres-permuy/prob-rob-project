# Project status and how to continue

Last updated 2026-12-12 (Howard). Full design: [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md). Setup and test commands: [README](../README.md).

## Where we are

| Milestone | What it delivers | Status |
|---|---|---|
| M0 | Repo skeleton, plan, shared data contracts | done |
| M1 | Phase 0 simulation checks ([findings](phase0_findings.md)) | done |
| M2 | ESKF core (6 configs), no ROS needed, unit + Monte-Carlo consistency tests | done |
| M3 | One Gazebo trial end to end: launch, trajectory player, noise, recording, validation | done |
| M4 | Offline replay of a recorded trial through all 6 filters, plus scoring and figures | done |
| M5 | Batch runner, noise tuning, 5-seed pilot | **in progress** |
| M6 | Main sweep, statistics, report figures and tables | to do |
| M7 | Live RViz demo, final README, report hand-off | to do |

There are 90 tests, and all of them pass.

## How it works

1. **Simulate.** `trial_launch.py` runs one headless Gazebo trial: the TurtleBot3 drives a fixed trajectory with wheel slip and command noise, and everything is recorded to a bag (about 5 MB per trial). One trial takes about 20 s at 3× real time.
2. **Replay.** `replay_bag` feeds the bag through all 6 filters offline in about 2 s. Sensor noise is added at this step, so one simulation serves every noise level. Ground truth never reaches a filter.
3. **Score.** `eskf_eval.trial` compares each filter with Gazebo ground truth. Accuracy is ATE, drift and heading error. Consistency is NEES/NIS: are the filter's error bars honest?
4. **Batch.** `run_sweep` does steps 1–3 for a whole grid of trials, several in parallel, and resumes after a crash.

## Results so far (untuned, one trial; for orientation, not for the report)

- Encoder-based filters drift about 0.8% of the distance driven, about the same as the robot's own `/odom`.
- IMU-only with the constant-velocity model drifts metres: nothing measures speed, so accelerometer bias is integrated twice. That is expected, and the filter knows it (its σ is large).
- Every filter was overconfident before tuning, which is the reason for M5 tuning.
- The filter's gyro-bias estimate was absorbing wheel-slip error, so adding the gyro didn't fix heading. Static IMU calibration fixes this: at 50% slip, encoders + IMU heading error drops from 4.4° to 1.4°.

## Decisions already made (please keep these, or raise them with the group)

- **Physics and speed:** DART physics only, 3× real time, 3 trials in parallel.
- **Nominal point:** slip 0.12, cmd noise 0.01.
- **Command-driven model:** the angular part is the Lab 4 lag model. The linear part is an acceleration-limited tracker, because DiffDrive ramps at 1 m/s².
- **Tuning:** shared by component. Each sensor's noise is set once and used by every filter with that sensor, and each motion model's noise once per model. It is tuned only on dedicated tuning runs (seeds 9000+).
- **Static IMU calibration** from the 3 s the robot sits parked before each run is on. "Off" is replayed as an ablation.
- **Filter sensor noise** = √(tuned extra² + injected²), so it follows every swept noise level.

## Finishing M5 (in progress on Howard's machine)

```bash
# inside the venv, with ROS and the workspace sourced (see README)
python -m eskf_sim.run_sweep tuning              # 12 tuning trials (recorded)
python -m eskf_eval.tune ~/eskf_runs/tuning      # fits 9 shared noise values (about 10 min)
#  -> copy the "frozen values" it prints into eskf_odom/config/eskf_configs.yaml
python -m eskf_sim.run_sweep pilot               # 105 trials: records, replays and scores
#  -> ~/eskf_runs/pilot/metrics_all.csv; check the slip range and how many seeds N we need
```

Recorded runs live outside git (`~/eskf_runs/`). Anyone can regenerate them with the same commands and seeds.

## Open tasks (pick one up)

- **M5:** freeze the tuned values, then look at the pilot results: is the slip grid `[0, 0.12, 0.25, 0.5, 1.0]` informative, and is N = 20 / 10 enough?
- **M6:** a `sweeps/main.yaml` (N = 20 at nominal, N = 10 per sweep point) and statistics: bootstrap CIs, Friedman + 7 Holm-corrected Wilcoxon tests (plan §6). Also report figures F1–F8 and tables T1–T3; per-trial F1/F2 already exist in `eval/eskf_eval/plots.py`.
- **M7:** a live `eskf_node` for an RViz demo (the core is shared with replay, see `eskf_odom/core/runner.py`), plus a final README.
- **Report:** method write-up from plan §4–§6 and `phase0_findings.md`.
