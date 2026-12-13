# Sweep summary: main

240 trials, 3 trajectories, seeds [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010, 1011, 1012, 1013, 1014, 1015, 1016, 1017, 1018, 1019].

## Nominal point (slip 0.12, cmd noise 0.01), medians over trajectories × seeds

| config | ate_rmse_m | final_drift_pct | heading_rmse_deg | anees | pct_in_3sigma_all |
|---|---|---|---|---|---|
| enc_cv | 0.0193 | 0.497 | 1.96 | 39.7 | 60.5 |
| imu_cv | 19.2 | 715 | 0.0419 | 14.2 | 38.5 |
| encimu_cv | 0.0216 | 0.209 | 0.0366 | 73.8 | 23.9 |
| enc_cmd | 0.0222 | 0.424 | 1.57 | 78.1 | 22.2 |
| imu_cmd | 0.0219 | 0.408 | 0.0445 | 79.2 | 22.6 |
| encimu_cmd | 0.0193 | 0.282 | 0.0556 | 91.5 | 20.9 |
| odom | 0.0195 | 0.493 | 2.1 | – | – |

## Planned paired comparisons (ATE), nominal point

| comparison | n | median ratio A/B | frac A better | d_z | wilcoxon p (uncorrected) | N for 80% power |
|---|---|---|---|---|---|---|
| enc: cmd vs cv | 60 | 1.06 | 0.4 | 0.377 | 0.0204 | 92 |
| imu: cmd vs cv | 60 | 0.00175 | 1 | -8.57 | 1.63e-11 | 1 |
| enc+imu: cmd vs cv | 60 | 0.901 | 0.8 | -0.767 | 2.84e-06 | 23 |
| cv: enc+imu vs enc | 60 | 1.12 | 0.367 | 0.0684 | 0.977 | 2.79e+03 |
| cv: enc+imu vs imu | 60 | 0.00148 | 1 | -8.72 | 1.63e-11 | 1 |
| cmd: enc+imu vs enc | 60 | 0.795 | 0.633 | -0.668 | 2.63e-05 | 30 |
| cmd: enc+imu vs imu | 60 | 0.868 | 0.9 | -1.3 | 1.74e-10 | 8 |

## Added sensor noise (offline), median ATE (m) at the nominal point

| config | enc0_imu1 | enc0.1_imu1 | enc0.2_imu1 | enc0.4_imu1 | enc0_imu10 | enc0_imu30 |
|---|---|---|---|---|---|---|
| enc_cv | 0.0193 | 0.0227 | 0.0253 | 0.0352 | 0.0193 | 0.0193 |
| imu_cv | 19.2 | 19.2 | 19.2 | 19.2 | 18.2 | 18.2 |
| encimu_cv | 0.0216 | 0.0217 | 0.0219 | 0.0226 | 0.0228 | 0.0242 |
| enc_cmd | 0.0222 | 0.0223 | 0.0227 | 0.0231 | 0.0222 | 0.0222 |
| imu_cmd | 0.0219 | 0.0219 | 0.0219 | 0.0219 | 0.0232 | 0.0267 |
| encimu_cmd | 0.0193 | 0.0193 | 0.0193 | 0.0196 | 0.0201 | 0.0218 |
| odom | 0.0195 | 0.0195 | 0.0195 | 0.0195 | 0.0195 | 0.0195 |

## Command noise (slip 0.12, seeds 1000-1009), median ATE (m)

| config | cmd 0 | cmd 0.01 | cmd 0.03 |
|---|---|---|---|
| enc_cv | 0.0199 | 0.0193 | 0.0283 |
| imu_cv | 1.04 | 16.9 | 28.1 |
| encimu_cv | 0.0131 | 0.0208 | 0.0327 |
| enc_cmd | 0.0226 | 0.0218 | 0.0664 |
| imu_cmd | 0.0153 | 0.0238 | 0.127 |
| encimu_cmd | 0.0139 | 0.0201 | 0.0718 |
| odom | 0.0211 | 0.019 | 0.0227 |

## Reference-point check (eval/scripts/lever_arm.py), nominal point

| config | ATE (m) | ATE, lever removed (m) | ANEES | ANEES, lever removed |
|---|---|---|---|---|
| enc_cv | 0.0193 | 0.0205 | 39.7 | 13.7 |
| imu_cv | 19.2 | 19.2 | 14.2 | 14.2 |
| encimu_cv | 0.0216 | 0.0131 | 73.8 | 21.2 |
| enc_cmd | 0.0222 | 0.0191 | 78.1 | 27.7 |
| imu_cmd | 0.0219 | 0.0101 | 79.2 | 18.4 |
| encimu_cmd | 0.0193 | 0.00784 | 91.5 | 17.3 |
| odom | 0.0195 | 0.0237 | – | – |

## Statistics at the nominal point (N = 60 trials)

Trials flagged stuck (true path < 80 % of nominal), all physics points: 0 of 240.

Friedman test across the six configs (ATE, 60 trials): χ² = 154.7, p = 1.4e-31.

### T1 Accuracy: median [95% BCa CI]

| config | n | ATE RMSE (m) | final drift (%) | heading RMSE (deg) |
|---|---|---|---|---|
| enc_cv | 60 | 0.0193 [0.0186, 0.0203] | 0.497 [0.46, 0.554] | 1.96 [1.62, 2.16] |
| imu_cv | 60 | 19.2 [13.3, 21.4] | 715 [536, 790] | 0.0419 [0.0403, 0.0501] |
| encimu_cv | 60 | 0.0216 [0.0201, 0.0224] | 0.209 [0.161, 0.276] | 0.0366 [0.0344, 0.0479] |
| enc_cmd | 60 | 0.0222 [0.0207, 0.0228] | 0.424 [0.361, 0.538] | 1.57 [1.3, 2.05] |
| imu_cmd | 60 | 0.0219 [0.019, 0.026] | 0.408 [0.362, 0.464] | 0.0445 [0.0414, 0.0495] |
| encimu_cmd | 60 | 0.0193 [0.0168, 0.0215] | 0.282 [0.232, 0.319] | 0.0556 [0.0496, 0.0652] |
| odom | 60 | 0.0195 [0.0187, 0.0198] | 0.493 [0.464, 0.528] | 2.1 [1.73, 2.31] |

### T2 Consistency: median [95% BCa CI]

| config | n | ANEES | % NEES in 95% band | % inside ±3σ | NIS/dof enc | NIS/dof imu |
|---|---|---|---|---|---|---|
| enc_cv | 60 | 39.7 [33.8, 44.4] | 29.6 [26.4, 31.9] | 60.5 [58.3, 63.2] | 2.1 [2, 2.13] | – |
| imu_cv | 60 | 14.2 [12, 16.5] | 22.2 [14.7, 26.8] | 38.5 [33.8, 42.9] | – | 0.665 [0.604, 0.7] |
| encimu_cv | 60 | 73.8 [69.5, 78.4] | 13.9 [13.4, 14.5] | 23.9 [19.1, 26.6] | 1.68 [1.6, 1.74] | 0.72 [0.656, 0.76] |
| enc_cmd | 60 | 78.1 [65.7, 91.3] | 11.2 [5.41, 13.6] | 22.2 [14.1, 40.8] | 1.22 [1.17, 1.31] | – |
| imu_cmd | 60 | 79.2 [63.7, 104] | 12.2 [11.6, 14] | 22.6 [21.8, 23.7] | – | 0.807 [0.785, 0.843] |
| encimu_cmd | 60 | 91.5 [79.3, 121] | 12.5 [10.8, 13.7] | 20.9 [19.2, 22.2] | 1.61 [1.56, 1.64] | 0.764 [0.753, 0.793] |
| odom | 60 | – | – | – | – | – |

### T3 Planned paired comparisons (Wilcoxon on log ATE, Holm-corrected)

| comparison | n | median ratio A/B [95% CI] | A better in | p | p (Holm) | significant (0.05) |
|---|---|---|---|---|---|---|
| enc: cmd vs cv | 60 | 1.06 [0.985, 1.12] | 40 % | 0.0204 | 0.0408 | yes |
| imu: cmd vs cv | 60 | 0.00175 [0.00143, 0.00218] | 100 % | 1.63e-11 | 1.14e-10 | yes |
| enc+imu: cmd vs cv | 60 | 0.901 [0.868, 0.927] | 80 % | 2.84e-06 | 1.14e-05 | yes |
| cv: enc+imu vs enc | 60 | 1.12 [1.08, 1.16] | 37 % | 0.977 | 0.977 | no |
| cv: enc+imu vs imu | 60 | 0.00148 [0.00133, 0.00194] | 100 % | 1.63e-11 | 1.14e-10 | yes |
| cmd: enc+imu vs enc | 60 | 0.795 [0.733, 0.978] | 63 % | 2.63e-05 | 7.89e-05 | yes |
| cmd: enc+imu vs imu | 60 | 0.868 [0.797, 0.914] | 90 % | 1.74e-10 | 8.71e-10 | yes |

## Figures

![S1_ate_vs_slip](S1_ate_vs_slip.png)
![S2_anees_vs_slip](S2_anees_vs_slip.png)
![S3_heading_vs_slip](S3_heading_vs_slip.png)
![S4_calibration](S4_calibration.png)
![S5_paired](S5_paired.png)
![S6_sensor_noise](S6_sensor_noise.png)
![S7_measured_vs_tuned](S7_measured_vs_tuned.png)
![S8_cmd_noise](S8_cmd_noise.png)
![S9_lever_arm](S9_lever_arm.png)
![F1_figure8](F1_figure8.png)
![F2_figure8](F2_figure8.png)
![F1_lab4_70s](F1_lab4_70s.png)
![F2_lab4_70s](F2_lab4_70s.png)
![F1_square_1m](F1_square_1m.png)
![F2_square_1m](F2_square_1m.png)
