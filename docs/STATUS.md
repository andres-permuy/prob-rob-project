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
| M5 | Batch runner, noise values measured against ground truth, 5-seed pilot | done |
| M6 | Main sweep (240 trials), statistics, report figures and tables | done: **[RESULTS.md](RESULTS.md)** |
| M7 | Live RViz demo, final README, report hand-off | to do |

There are 97 tests, and all of them pass.

## How it works

1. **Simulate.** `trial_launch.py` runs one headless Gazebo trial: the TurtleBot3 drives a fixed trajectory with wheel slip and command noise, and everything is recorded to a bag (about 5 MB per trial). One trial takes about 20 s at 3× real time.
2. **Replay.** `replay_bag` feeds the bag through all 6 filters offline in about 2 s. Sensor noise is added at this step, so one simulation serves every noise level. Ground truth never reaches a filter.
3. **Score.** `eskf_eval.trial` compares each filter with Gazebo ground truth. Accuracy is ATE, drift and heading error. Consistency is NEES/NIS: are the filter's error bars honest?
4. **Batch.** `run_sweep` does steps 1–3 for a whole grid of trials, several in parallel, and resumes after a crash.

## Results (main sweep, details in [RESULTS.md](RESULTS.md))

- **Heading:** any filter with the gyro holds 0.04–0.06°, against about 2° for encoders and `/odom`.
- **Position:** as scored, everything with a speed source ties at about 2 cm. About 1 cm of that is a shared reference-point offset (lever arm) between ground truth and the robot's turning point. With it removed, encoders + IMU + CMD reaches 0.78 cm, 2.9× better than `/odom`, in 60/60 trials.
- **Process model:** the CMD model rescues IMU-only (19 m → 2 cm) and helps encoders + IMU (−10%). It slightly hurts encoder-only, and it is the model most sensitive to command noise.
- **Consistency:** all filters are overconfident (ANEES 14–92) although NIS ≈ 1. The missing error is time-correlated slip and the lever arm. Tuning Q for ANEES ≈ 3 costs 2–3× in heading.
- **Static IMU calibration** is essential under slip: without it, heading error is about 10° at slip 1.0.

## Decisions already made (please keep these, or raise them with the group)

- **Physics and speed:** DART physics only, 3× real time, 3 trials in parallel.
- **Nominal point:** slip 0.12, cmd noise 0.01.
- **Command-driven model:** the angular part is the Lab 4 lag model. The linear part is an acceleration-limited tracker, because DiffDrive ramps at 1 m/s².
- **Noise values are measured, not tuned.** Every R and Q value, the CMD gains and the calibrated-bias σ are measured against ground truth on dedicated tuning runs (seeds 9000+, `eval/scripts/measure_noise.py`), shared by component. Tuning for consistency alone was degenerate: it inflated Q until the model carried no information. The consistency-tuned set is replayed as the `constuned` variant (plan §6c.10).
- **Static IMU calibration** from the last 2 s of the parked window is on. "Off" is replayed as an ablation (`nocal`).
- **Filter sensor noise** = √(measured extra² + injected²), so it follows every swept noise level.
- **Main sweep:** slip {off, 0.12, 0.25, 0.5, 1.0} and cmd noise {0, 0.01, 0.03}, one at a time around the nominal point. There are 10 paired seeds per point and 20 at nominal, times 3 trajectories. Offline sensor noise: encoder +0.1/0.2/0.4, IMU ×10/×30.

## Reproducing (inside the venv, with ROS and the workspace sourced; see README)

```bash
python -m eskf_sim.run_sweep tuning && python eval/scripts/measure_noise.py ~/eskf_runs/tuning
python -m eskf_sim.run_sweep main && python -m eskf_sim.run_sweep main_nominal_extra   # ~1 h
python -m eskf_eval.collect ~/eskf_runs/main
python eval/scripts/lever_arm.py ~/eskf_runs/tuning ~/eskf_runs/main
python -m eskf_eval.sweep_report ~/eskf_runs/main --out docs/results/main
```

Recorded runs live outside git (`~/eskf_runs/`; main is about 18 GB, roughly 75 MB per trial including its replayed estimates). The report figures, tables and a gzipped metric table are committed under `docs/results/main/`.

## Open tasks (pick one up)

- **Decide:** should the report's primary accuracy numbers be scored at `base_footprint` (pre-registered, current) or with the calibrated lever arm removed? Recommendation: `base_footprint` primary, lever arm as a sensitivity analysis (RESULTS.md finding 3).
- **Explain:** why IMU-only CV gets *better* as slip increases (RESULTS.md, consistency section).
- **M7:** a live `eskf_node` for an RViz demo (the core is shared with replay, see `eskf_odom/core/runner.py`), plus a final README.
- **Report:** method write-up from plan §4–§6, `phase0_findings.md` and RESULTS.md. All figures are ready in `docs/results/main/`.
