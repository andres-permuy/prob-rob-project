"""Measure every filter noise value against ground truth on the tuning sweep (plan §6c.10).

    python eval/scripts/measure_noise.py ~/eskf_runs/tuning

Run inside the eval venv with the ROS workspace sourced. Uses the moving window of each trial
(start + 0.5 s to end - 0.5 s). Ground-truth rates come from differentiating the 100 Hz pose
(5-sample smoothing), so every number is a slight overestimate (upper end), never an
underestimate.

  R  (sensor residuals)      gyro z - true yaw rate (after parked-window bias removal),
                             accel x - true accel, wheel speed - true wheel speed (50 Hz)
  Q  (process mismatch)      CV:  Var(w(t+tau) - w(t))/tau and the same for a
                             CMD: start the CMD model at the true (v, w, a), propagate tau on
                                  the intended /cmd_vel, compare with truth: Var(e)/tau
  CMD gains G_v, G_w         least squares true = G * commanded, steady state only (> 0.3 s
                             after any command change)
Correlation time = first lag where the autocorrelation drops below 1/e.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from eskf_eval.io_bag import read_gt_and_markers
from eskf_odom import contracts as c
from eskf_odom.core.config import load_runner_configs
from eskf_odom.core.process_models import make_process_model
from eskf_odom.core.state import A, N, V, W
from eskf_odom.replay_bag import read_inputs

K5 = np.ones(5) / 5


def truth_rates(gt):
    t = gt.t.to_numpy()
    th = np.unwrap(gt.theta.to_numpy())
    w = np.convolve(np.gradient(th, t), K5, 'same')
    v = np.convolve(np.gradient(gt.x.to_numpy(), t) * np.cos(th)
                    + np.gradient(gt.y.to_numpy(), t) * np.sin(th), K5, 'same')
    a = np.convolve(np.gradient(v, t), K5, 'same')
    return t, v, w, a


def corr_time(x, dt):
    x = x - x.mean()
    ac = np.correlate(x, x, 'full')[len(x) - 1:]
    ac /= ac[0]
    below = np.where(ac < 1 / np.e)[0]
    return below[0] * dt if below.size else np.nan


def main(sweep_dir: Path) -> None:
    cfg = load_runner_configs(ids=['enc_cmd'])['enc_cmd']
    r_w, sep = float(cfg.robot['wheel_radius']), float(cfg.robot['wheel_separation'])
    cmd_model = make_process_model('cmd', cfg.process_params, cfg.noise)
    sens = {k: [] for k in ('gyro', 'accel', 'enc')}
    tau_c = {k: [] for k in sens}
    cv = {tau: ([], []) for tau in (0.02, 0.1)}
    cmd = {0.02: ([], [])}
    gain = np.zeros(4)   # sum(true_v*u_v), sum(u_v^2), sum(true_w*u_w), sum(u_w^2)
    for td in sorted(p for p in sweep_dir.iterdir() if (p / c.DONE_FILE).exists()):
        gt, mk = read_gt_and_markers(td)
        t0, t1 = mk['start'], mk['end']
        t, v, w, a = truth_rates(gt)
        ev = read_inputs(td / c.BAG_DIR)['events']
        imu = np.array([(e[0], e[3], e[4]) for e in ev if e[2] == 'imu'])
        enc = np.array([(e[0], e[3], e[4]) for e in ev if e[2] == 'joints'])
        cmds = np.array([(e[0], e[3], e[4]) for e in ev if e[2] == 'cmd'])
        park = imu[(imu[:, 0] > t0 - 2) & (imu[:, 0] < t0)]
        mi = imu[(imu[:, 0] > t0 + 0.5) & (imu[:, 0] < t1 - 0.5)]
        rg = mi[:, 1] - park[:, 1].mean() - np.interp(mi[:, 0], t, w)
        ra = mi[:, 2] - park[:, 2].mean() - np.interp(mi[:, 0], t, a)
        me = enc[(enc[:, 0] > t0 + 0.5) & (enc[:, 0] < t1 - 0.5)][::10]
        vg, wg = np.interp(me[:, 0], t, v), np.interp(me[:, 0], t, w)
        re = np.r_[me[:, 1] - (vg + sep / 2 * wg) / r_w, me[:, 2] - (vg - sep / 2 * wg) / r_w]
        for k, r, dt in (('gyro', rg, 0.005), ('accel', ra, 0.005), ('enc', re, 0.02)):
            sens[k].append(r)
            tau_c[k].append(corr_time(r[: len(r) // (2 if k == 'enc' else 1)], dt))
        chg = np.r_[True, np.any(np.abs(np.diff(cmds[:, 1:], axis=0)) > 1e-6, axis=1)]
        t_chg = cmds[chg, 0]
        last = t_chg[np.searchsorted(t_chg, cmds[:, 0], 'right') - 1]
        st = cmds[(cmds[:, 0] - last > 0.3) & (cmds[:, 0] > t0) & (cmds[:, 0] < t1)]
        vt, wt = np.interp(st[:, 0], t, v), np.interp(st[:, 0], t, w)
        gain += [np.sum(vt * st[:, 1]), np.sum(st[:, 1] ** 2), np.sum(wt * st[:, 2]), np.sum(st[:, 2] ** 2)]
        for tau, (ew, ea) in cv.items():
            ts = np.arange(t0 + 0.5, t1 - 0.5 - tau, 0.02)
            ew.append(np.interp(ts + tau, t, w) - np.interp(ts, t, w))
            ea.append(np.interp(ts + tau, t, a) - np.interp(ts, t, a))
        for tau, (ev_, ew_) in cmd.items():
            for ts in np.arange(t0 + 0.5, t1 - 0.5 - tau, 0.02):
                x = np.zeros(N)
                x[V], x[W], x[A] = np.interp(ts, t, v), np.interp(ts, t, w), np.interp(ts, t, a)
                tt = ts
                while tt < ts + tau - 1e-9:
                    dt = min(0.005, ts + tau - tt)
                    i = np.searchsorted(cmds[:, 0], tt, side='right') - 1
                    x = cmd_model.propagate(x, cmds[i, 1:] if i >= 0 else np.zeros(2), dt)
                    tt += dt
                ev_.append(x[V] - np.interp(ts + tau, t, v))
                ew_.append(x[W] - np.interp(ts + tau, t, w))

    print('R (sensor residuals while moving):')
    for k in sens:
        r = np.concatenate(sens[k])
        print(f'  {k:5s}  mean {r.mean():+.4g}  std {r.std():.4g}  RMS {np.sqrt(np.mean(r ** 2)):.4g}'
              f'  corr. time {np.nanmedian(tau_c[k]):.3g} s')
    print('Q (one-step model mismatch, Var(e)/tau):')
    for tau, (ew, ea) in cv.items():
        print(f'  CV  tau {tau:.2f} s   q_omega {np.concatenate(ew).var() / tau:.3g}'
              f'   q_a {np.concatenate(ea).var() / tau:.3g}')
    for tau, (ev_, ew_) in cmd.items():
        print(f'  CMD tau {tau:.2f} s   q_v {np.var(ev_) / tau:.3g}   q_omega {np.var(ew_) / tau:.3g}')
    print(f'CMD steady-state gains: G_v {gain[0] / gain[1]:.4f}   G_w {gain[2] / gain[3]:.4f}')
    n_gyro = 400  # 2 s parked window at 200 Hz
    print(f'calibrated gyro-bias std: {float(cfg.noise["gyro_std_gz"]) / np.sqrt(n_gyro):.2g} rad/s '
          f'(gz std / sqrt({n_gyro}); frozen value keeps a 2x margin)')


if __name__ == '__main__':
    main(Path(sys.argv[1]).expanduser())
