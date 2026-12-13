# Results: main experiment (M6)

Generated 2026-12-12 from 240 simulated trials (0 failed, 0 stuck). All numbers and figures can be regenerated:

```bash
python -m eskf_sim.run_sweep main && python -m eskf_sim.run_sweep main_nominal_extra   # ~1 h of sim
python -m eskf_eval.collect ~/eskf_runs/main
python eval/scripts/lever_arm.py ~/eskf_runs/tuning ~/eskf_runs/main                     # S9, ~1 min
python -m eskf_eval.sweep_report ~/eskf_runs/main --out docs/results/main
```

Full tables with confidence intervals: [results/main/summary.md](results/main/summary.md). The raw metric table (one row per trial × noise level × config) is `results/main/metrics_all.csv.gz`.

## Design in one paragraph

Three open-loop trajectories are used: `square_1m` (4.0 m, turns in place), `figure8` (3.8 m) and `lab4_70s` (7.5 m). The physics sweep varies wheel slip compliance {off, 0.12, 0.25, 0.5, 1.0} at cmd noise 0.01, and cmd noise {0, 0.01, 0.03} at slip 0.12. There are 10 seeds per point, shared across points so comparisons are paired, plus 10 extra seeds at the nominal point (slip 0.12, cmd noise 0.01), giving **N = 60 there**. Each recorded trial is replayed offline through all six filters, at the base sensor noise and at five added-noise levels (encoder +0.1/0.2/0.4 rad/s, IMU ×10/×30). It is also replayed for two variants: no static IMU calibration, and the consistency-tuned Q. Every filter noise value was **measured against ground truth on separate tuning runs** (seeds 9000+), not tuned on these results (plan §6c.10).

## Headline findings

1. **The gyro is what matters for heading.** Every filter with an IMU holds heading to 0.04–0.06° RMSE at the nominal point. Encoder-only filters and `/odom` drift to 1.6–2.1°, about 40× worse. Under heavy slip (1.0), encoder heading reaches 6–22° while IMU-aided CV filters stay below 0.1° (S3).

2. **Position accuracy: as scored, everything with a speed source ties at about 2 cm.** That changes once a shared reference-point error is removed (finding 3). As scored at `base_footprint` (T1), the median ATE is 1.93 cm for encimu_cmd, 1.93 for enc_cv and 1.95 for `/odom`. The Friedman test still separates the configs (χ² = 155, p = 1e-31), but mostly because of IMU-only CV. Final drift does show the IMU's benefit: 0.21% of distance for encimu_cv vs 0.49% for `/odom`.

3. **About 1 cm of everyone's error is a reference-point offset, not filter error (S9).** The heading-locked filters' errors oscillate with heading in every trial (F2). This is the signature of a lever arm between the ground-truth frame and the point the robot actually turns about. Phase 0 already saw it as a 0.9 cm circle traced by ground truth when spinning in place. The fitted offset is the same in every trial (body-frame y ≈ −1 cm, seed-to-seed sd 0.1 cm).

   One fixed d = (−0.25, −1.11) cm was calibrated **on the tuning sweep only** and applied to every main trial, all configs alike. With it removed:

   | nominal, N = 60 | ATE as scored | ATE, lever removed | vs `/odom` (paired) |
   |---|---|---|---|
   | encimu_cmd | 1.93 cm | **0.78 cm** | 0.35×, better in 60/60 trials |
   | imu_cmd | 2.19 | 1.01 | 0.47×, 60/60 |
   | encimu_cv | 2.16 | 1.31 | 0.48×, 60/60 |
   | enc_cv | 1.93 | 2.05 | heading drift dominates |
   | `/odom` | 1.95 | 2.37 | – |

   The wheel geometry in the model is symmetric: wheels at y = ±0.144 m on the axle through `base_footprint`. So the offset is a contact or caster effect, not a mislabelled frame. It is not observable from wheel, IMU or command data, so no onboard filter can remove it.

   **Team decision needed:** report the pre-registered `base_footprint` numbers as primary and S9 as a sensitivity analysis (my recommendation), or the reverse.

4. **The process model matters most when nothing measures speed** (T3, S5):
   - **IMU-only:** CMD vs CV is 0.0018×, from 19 m to 2.2 cm. Commanded velocity is the only speed information the IMU-only filter has; with CV it double-integrates accelerometer noise and diverges.
   - **Encoders + IMU:** CMD is 10% better than CV (p = 1e-5). With the lever arm removed, it is 25% better.
   - **Encoders only:** CMD is 6% *worse* (p = 0.04 after Holm). The command model adds nothing that the encoders don't already measure, and it is mis-specified when wheels slip.

5. **Wheel slip: fusing the IMU makes the error grow much more slowly** (S1, S9 right). From slip off to 1.0, encoder-only and `/odom` ATE grows 3–9× depending on the trajectory, reaching 6–13 cm. Lever-removed encimu_cmd only grows 0.7 → 1.7 cm. CMD filters lose some heading accuracy under heavy slip, 0.05° → 0.2–0.7° (S3), because the command model assumes the wheels deliver the commanded ω.

6. **Command noise hurts the CMD model, as expected** (S8). The robot executes noisy commands, while the CMD model sees the intended ones. At cmd noise 0.03, CMD-model ATE grows 3–5× (encimu_cmd 2.0 → 7.2 cm) and ANEES reaches 500–1900. CV filters only grow about 1.5× (encimu_cv 2.1 → 3.3 cm), and `/odom` barely changes (1.9 → 2.3 cm). With noise-free commands (cmd 0), the IMU-aided filters beat `/odom` even as scored: 1.3–1.5 cm vs 2.1 cm.

7. **Static IMU calibration is essential** (S4). Without the 2 s parked-window bias estimate, the gyro-bias state absorbs slip-induced heading error. IMU-aided heading error is then 0.3–0.6° with slip off, growing to about 10° at slip 1.0. With calibration it stays at 0.03–0.5°. IMU-only CV is unaffected, because it has no encoder information to conflict with.

8. **Added sensor noise barely matters at these levels** (S6). Encoder noise +0.4 rad/s raises enc_cv ATE 1.93 → 3.52 cm, but encimu_cv only 2.16 → 2.26 cm: the gyro carries heading. IMU noise ×30 raises encimu_cmd 1.93 → 2.18 cm. The filter R follows the injected noise, so NIS stays near 1.

## Consistency (T2, S2, S7)

- **All filters are overconfident:** nominal ANEES is 14–92, against an ideal of 3, and only 21–60% of samples fall inside ±3σ.
- **The sensor models are right:** encoder NIS/dof is 1.2–2.1 and IMU NIS/dof is 0.67–0.81. So the measurement models are fine. What is missing is time-correlated error that no sensor sees: slip-induced heading or scale error, and the lever arm. Removing the lever arm alone cuts ANEES 3–5× (encimu_cmd 91 → 17).
- **The trade-off (S7):** raising Q until ANEES ≈ 3 (the `constuned` variant) gives ANEES 0.6–7. But it costs the IMU-aided filters 2–3× in heading (encimu_cmd 0.056° → 0.14°), because the inflated ω noise lets slip leak into heading. We kept measured noise as primary and report the tuned set as this trade-off.
- **IMU-only CV is the odd one out.** Both its ATE (10–100 m → 0.5–4 m) and its ANEES fall as slip increases (S1, S2). **We have not explained this yet**; the parked-window accelerometer calibration is the first suspect. It diverges by metres at every slip level, so treat it as the "no speed sensor" reference, not a contender.

## Figures

| | |
|---|---|
| [S1](results/main/S1_ate_vs_slip.png) ATE vs slip, per trajectory | [S2](results/main/S2_anees_vs_slip.png) ANEES vs slip |
| [S3](results/main/S3_heading_vs_slip.png) heading vs slip | [S4](results/main/S4_calibration.png) IMU calibration on/off |
| [S5](results/main/S5_paired.png) 7 planned paired comparisons | [S6](results/main/S6_sensor_noise.png) added sensor noise |
| [S7](results/main/S7_measured_vs_tuned.png) measured vs consistency-tuned Q | [S8](results/main/S8_cmd_noise.png) command noise |
| [S9](results/main/S9_lever_arm.png) reference-point (lever-arm) check | F1/F2 per trajectory: median encimu_cmd trial, paths and errors ±3σ |

## Caveats

- The open-loop trajectories are short (about 30–70 s). Drift percentages would grow on longer runs, especially for encoder heading.
- One robot model and one physics engine (DART). The lever arm and the slip behaviour are properties of this simulation.
- The ground-truth twist is biased (Phase 0 #9), so only the ground-truth pose is used, and every Q value is a slight overestimate (measure_noise.py docstring).
