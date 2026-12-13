"""Gather every trial's metrics.csv in a sweep into one long table.

    python -m eskf_eval.collect <sweep_dir>     -> <sweep_dir>/metrics_all.csv

One row per (trial, offline grid id, config), with the trial's physics parameters attached.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from eskf_odom import contracts as c


def collect_sweep(sweep_dir: str | Path, write: bool = True) -> pd.DataFrame:
    sweep_dir = Path(sweep_dir)
    frames = []
    for trial_dir in sorted(p for p in sweep_dir.iterdir() if p.is_dir() and not p.name.startswith('_')):
        if not (trial_dir / c.DONE_FILE).exists():
            continue
        meta = yaml.safe_load((trial_dir / c.METADATA_FILE).read_text()) or {}
        for mfile in sorted((trial_dir / c.EST_DIR).glob('*/metrics.csv')):
            df = pd.read_csv(mfile)
            df.insert(0, 'grid', mfile.parent.name)
            df.insert(0, 'seed', meta.get('seed'))
            df.insert(0, 'trajectory', meta.get('trajectory'))
            df.insert(0, 'trial', trial_dir.name)
            for k, v in (meta.get('params') or {}).items():
                df[k] = v
            df['nominal_path_m'] = meta.get('trajectory_path_length_m')
            frames.append(df)
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if write and not out.empty:
        out.to_csv(sweep_dir / 'metrics_all.csv', index=False)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description='Collect per-trial metrics of a sweep.')
    ap.add_argument('sweep_dir')
    a = ap.parse_args(argv)
    df = collect_sweep(a.sweep_dir)
    print(f'{len(df)} rows -> {Path(a.sweep_dir) / "metrics_all.csv"}')


if __name__ == '__main__':
    main()
