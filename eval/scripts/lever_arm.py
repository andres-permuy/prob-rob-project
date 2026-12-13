"""Reference-point check: is part of the shared error floor a lever arm between the ground-truth
frame and the point the filters actually track?

    python eval/scripts/lever_arm.py ~/eskf_runs/tuning ~/eskf_runs/main [--out docs/results/main]

Model: a constant body-frame offset d gives an anchored error
    est - gt = R(theta_gt) d - R(theta_gt0) d.
1. Calibrate d on the TUNING sweep only (seeds 9000+): least squares per trial on the
   IMU-heading configs (their heading is accurate to <0.1 deg, so the regressor is clean),
   median over trials. Replays the tuning trials if their est/ is missing.
2. Apply that one fixed d to every main-sweep trial (all configs, /odom too) and recompute ATE
   and ANEES. Per-trial fitted d is reported as a diagnostic only.
Ground truth stays evaluation-only: d changes the scoring reference point, never a filter.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from eskf_eval.align import align, anchor
from eskf_eval.io_bag import load_estimates, read_gt_and_markers
from eskf_eval.metrics import pose_nees
from eskf_odom import contracts as c

GRID = 'enc0_imu1'
FIT_IDS = ('imu_cmd', 'encimu_cv', 'encimu_cmd')
NAME = re.compile(r'(?P<traj>.+)__slip(?P<slip>[^_]+)_cmd(?P<cmd>[^_]+)_sns[^_]+__s(?P<seed>\d+)')


def _aligned(td: Path, ids=None) -> dict[str, pd.DataFrame]:
    gt, mk = read_gt_and_markers(td)
    gt_a = anchor(gt, mk['start'])
    ests = load_estimates(td, GRID, ids=ids or c.ALL_IDS)
    out = {}
    for cid, est in ests.items():
        al = align(est, gt_a, mk['start'], mk['end'], reanchor=(cid == c.BASELINE_ID))
        out[cid] = al[al.gt_valid].reset_index(drop=True)
    return out


def lever_terms(al: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    th, th0 = al.gtheta.to_numpy(), al.gtheta.iloc[0]
    return np.cos(th) - np.cos(th0), np.sin(th) - np.sin(th0)


def fit_d(al: pd.DataFrame) -> np.ndarray:
    cc, ss = lever_terms(al)
    A = np.vstack([np.column_stack([cc, -ss]), np.column_stack([ss, cc])])
    b = np.concatenate([al.ex.to_numpy(), al.ey.to_numpy()])
    return np.linalg.lstsq(A, b, rcond=None)[0]


def remove_lever(al: pd.DataFrame, d) -> pd.DataFrame:
    cc, ss = lever_terms(al)
    out = al.copy()
    out['ex'] = al.ex - (cc * d[0] - ss * d[1])
    out['ey'] = al.ey - (ss * d[0] + cc * d[1])
    return out


def _ate(al):
    return float(np.sqrt(np.mean(al.ex ** 2 + al.ey ** 2)))


def _anees(al):
    if c.POSE_COV_COLUMNS[0] not in al or not np.isfinite(al[c.POSE_COV_COLUMNS[0]]).any():
        return np.nan
    return float(np.nanmean(pose_nees(al)))


def calibrate(tuning_dir: Path) -> tuple[np.ndarray, pd.DataFrame]:
    from eskf_odom.replay_bag import replay_trial
    rows = []
    for td in sorted(p for p in tuning_dir.iterdir() if (p / 'DONE').exists()):
        if not (td / c.EST_DIR / GRID).exists():
            replay_trial(td)
        m = NAME.match(td.name)
        for cid, al in _aligned(td, FIT_IDS).items():
            d = fit_d(al)
            rows.append({'trajectory': m['traj'], 'seed': m['seed'], 'config': cid,
                         'dx_cm': 100 * d[0], 'dy_cm': 100 * d[1]})
    fits = pd.DataFrame(rows)
    d = np.array([fits.dx_cm.median(), fits.dy_cm.median()]) / 100
    return d, fits


def apply(main_dir: Path, d: np.ndarray) -> pd.DataFrame:
    rows = []
    for td in sorted(p for p in main_dir.iterdir() if (p / 'DONE').exists()):
        m = NAME.match(td.name)
        for cid, al in _aligned(td).items():
            cor = remove_lever(al, d)
            dfit = fit_d(al)
            rows.append({'trial': td.name, 'trajectory': m['traj'], 'slip': m['slip'],
                         'cmd_noise': m['cmd'], 'seed': int(m['seed']), 'config': cid,
                         'ate_m': _ate(al), 'ate_lever_m': _ate(cor),
                         'anees': _anees(al), 'anees_lever': _anees(cor),
                         'dx_fit_cm': 100 * dfit[0], 'dy_fit_cm': 100 * dfit[1]})
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('tuning_dir', type=Path)
    ap.add_argument('main_dir', type=Path)
    ap.add_argument('--out', type=Path, default=None)
    a = ap.parse_args(argv)
    d, fits = calibrate(a.tuning_dir.expanduser())
    pd.set_option('display.width', 200)
    print('tuning-sweep fits (cm), median per trajectory × config:')
    print(fits.groupby(['trajectory', 'config'])[['dx_cm', 'dy_cm']].median().round(2))
    print(f'\nfixed lever arm d = ({100 * d[0]:.2f}, {100 * d[1]:.2f}) cm  (body frame, x fwd, y left)\n')
    res = apply(a.main_dir.expanduser(), d)
    out = a.out or a.main_dir.expanduser() / 'report'
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / 'lever_arm.csv', index=False)
    nom = res[(res.slip == '0.12') & (res.cmd_noise == '0.01')]
    t = nom.groupby('config')[['ate_m', 'ate_lever_m', 'anees', 'anees_lever', 'dy_fit_cm']].median()
    t = t.reindex([*c.CONFIG_IDS, c.BASELINE_ID])
    print('nominal point, medians over trials:')
    print(t.round(4))
    sl = res[res.cmd_noise == '0.01'].pivot_table(index='config', columns='slip',
                                                  values='ate_lever_m', aggfunc='median')
    print('\nlever-corrected ATE (m) vs slip:')
    print(sl.reindex([*c.CONFIG_IDS, c.BASELINE_ID]).round(4))
    (out / 'lever_arm_d.txt').write_text(f'{d[0]:.5f} {d[1]:.5f}\n')


if __name__ == '__main__':
    main()
