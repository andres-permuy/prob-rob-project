"""Evaluate one replayed trial: metrics table + F1/F2.

    python -m eskf_eval.trial <trial_dir> [--grid enc0_imu1] [--no-plots]

Writes <trial_dir>/est/<grid>/metrics.csv and fig/F1_trajectories.png, fig/F2_errors.png.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from eskf_odom import contracts as c

from .align import align, anchor
from .io_bag import load_estimates, read_gt_and_markers
from .metrics import trial_metrics


def evaluate_trial(trial_dir: str | Path, grid: str = 'enc0_imu1', plots: bool = True):
    trial_dir = Path(trial_dir)
    gt, markers = read_gt_and_markers(trial_dir)
    t0, t1 = markers['start'], markers['end']
    gt_a = anchor(gt, t0)
    ests = load_estimates(trial_dir, grid)
    aligned, rows = {}, []
    for cid, est in ests.items():
        al = align(est, gt_a, t0, t1, reanchor=(cid == c.BASELINE_ID))
        aligned[cid] = al
        m = trial_metrics(al, gt_a, t0, t1, est=None if cid == c.BASELINE_ID else est)
        rows.append({'config': cid, **m})
    table = pd.DataFrame(rows).set_index('config')
    out_dir = trial_dir / c.EST_DIR / grid
    table.to_csv(out_dir / 'metrics.csv')
    figs = []
    if plots:
        from .plots import fig_errors, fig_trajectories
        meta = yaml.safe_load((trial_dir / c.METADATA_FILE).read_text()) or {}
        title = f'{trial_dir.name}  ·  offline noise {grid}'
        if 'trajectory' in meta:
            title = f"{meta['trajectory'].get('name', '')}  ·  {title}" if isinstance(meta['trajectory'], dict) else title
        gt_win = gt_a[(gt_a.t >= t0) & (gt_a.t <= t1)]
        figs.append(fig_trajectories(aligned, gt_win, title, out_dir / 'fig' / 'F1_trajectories.png'))
        figs.append(fig_errors(aligned, title, out_dir / 'fig' / 'F2_errors.png'))
    return table, figs


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description='Evaluate one replayed trial.')
    ap.add_argument('trial_dir')
    ap.add_argument('--grid', default='enc0_imu1')
    ap.add_argument('--no-plots', action='store_true')
    a = ap.parse_args(argv)
    table, figs = evaluate_trial(a.trial_dir, a.grid, plots=not a.no_plots)
    with pd.option_context('display.width', 200, 'display.max_columns', 40,
                           'display.float_format', '{:.4g}'.format):
        print(table.T)
    for f in figs:
        print('wrote', f)


if __name__ == '__main__':
    main()
