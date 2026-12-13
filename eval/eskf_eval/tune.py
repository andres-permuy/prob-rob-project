"""Consistency tuning of the shared noise parameters on the tuning sweep (plan §6c.9).

    python -m eskf_eval.tune ~/eskf_runs/tuning [--workers 12] [--passes 3]

Shared by component: each parameter below is one value used by every config that has that
sensor / process model. The objective is filter *consistency*, measured on tuning trials only
(seeds never used for reported results):

    J = mean_c  log(ANEES_c / 3)^2  +  mean_{c,u}  log(NIS_{c,u} / dof)^2

over the six configs c and their update types u (encoders, imu); ANEES pools NEES over all
samples of all tuning trials (first 0.5 s after start excluded, P ~ 0 there). Minimised by
coordinate search on a log scale. Writes <sweep_dir>/tuning_result.yaml.
"""
from __future__ import annotations

import argparse
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from eskf_odom import contracts as c
from eskf_odom.core.config import load_runner_configs
from eskf_odom.core.noise_models import OfflineNoise
from eskf_odom.replay_bag import read_inputs, run_replay

from .align import align, anchor
from .io_bag import read_gt_and_markers
from .metrics import pose_nees

PARAMS = (  # override key, starting value if the configured value is 0
    ('common.noise.enc_std_extra', 0.02),
    ('common.noise.gyro_std_extra', 2e-4),
    ('common.noise.accel_std_extra', 0.05),
    ('common.noise.bg_random_walk', 1e-5),
    ('common.noise.ba_random_walk', 1e-3),
    ('common.process.cv.q_omega', 1.0),
    ('common.process.cv.q_a', 1.0),
    ('common.process.cmd.q_v', 1e-4),
    ('common.process.cmd.q_omega', 1e-3),
)
WIDE = [0.1, 0.3, 3.0, 10.0]
FINE = ([0.5, 2.0], [0.7, 1.4])


def factor_schedule(passes: int) -> list[list[float]]:
    """``passes - 2`` wide passes (a value can keep moving 10x per pass), then two fine ones."""
    return [WIDE] * max(1, passes - 2) + list(FINE[:max(0, passes - 1)])
NEES_SKIP_S = 0.5

_cache: dict = {}
_trials: list[str] = []


def _init(trials: list[str]) -> None:
    _trials[:] = trials


def _load(i: int):
    if i not in _cache:
        td = Path(_trials[i])
        gt, markers = read_gt_and_markers(td)
        meta = yaml.safe_load((td / c.METADATA_FILE).read_text())
        _cache[i] = (read_inputs(td / c.BAG_DIR), anchor(gt, markers['start']), markers, meta)
    return _cache[i]


def eval_trial(args) -> dict:
    """Sufficient statistics for one trial under one parameter set."""
    i, overrides = args
    inputs, gt_a, markers, meta = _load(i)
    t0, t1 = markers['start'], markers['end']
    cfgs = load_runner_configs(overrides=overrides)
    any_cfg = next(iter(cfgs.values()))
    seeds = meta.get('derived_seeds', {})
    noise = OfflineNoise(0.0, 1.0, float(any_cfg.noise['gyro_std_gz']),
                         float(any_cfg.noise['accel_std_gz']),
                         int(seeds.get('encoder_noise', 0)), int(seeds.get('spare', 1)))
    out = {}
    for cid, r in run_replay(inputs, cfgs, noise).items():
        est = pd.DataFrame(r.columns(), columns=list(c.EST_COLUMNS))
        al = align(est, gt_a, t0, t1)
        al = al[al.gt_valid & (al.t >= t0 + NEES_SKIP_S)]
        nees = pose_nees(al)
        nees = nees[np.isfinite(nees)]
        w = est[(est.t >= t0) & (est.t <= t1) & (est.nis_dof > 0)]
        nis = {ut: (float(g.nis.sum()), float(g.nis_dof.sum())) for ut, g in w.groupby('update_type')}
        out[cid] = {'nees_sum': float(nees.sum()), 'nees_n': int(nees.size), 'nis': nis,
                    'ate': float(np.sqrt(np.mean(al.ex ** 2 + al.ey ** 2))),
                    'heading_deg': float(np.degrees(np.sqrt(np.mean(al.eth ** 2))))}
    return out


def summarize(per_trial: list[dict]) -> dict:
    s = {}
    for cid in c.CONFIG_IDS:
        rows = [t[cid] for t in per_trial]
        anees = sum(r['nees_sum'] for r in rows) / max(1, sum(r['nees_n'] for r in rows))
        nis = {}
        for ut in ('encoders', 'imu'):
            num = sum(r['nis'].get(ut, (0, 0))[0] for r in rows)
            den = sum(r['nis'].get(ut, (0, 0))[1] for r in rows)
            if den > 0:
                nis[ut] = num / den
        s[cid] = {'anees': anees, 'nis_per_dof': nis,
                  'ate_median_m': float(np.median([r['ate'] for r in rows])),
                  'heading_median_deg': float(np.median([r['heading_deg'] for r in rows]))}
    return s


def objective(summary: dict, ref: dict | None = None, accuracy_weight: float = 0.0) -> float:
    """Consistency (+ optional accuracy) objective.

    Consistency alone has a degenerate optimum: inflate process / bias noise until the
    model carries no information, and the error bars become honest but the estimate worse.
    The accuracy term ``w * mean_c log(ATE_c / ATE_ref_c)`` prices that: with w = 1 a 10 %
    ATE loss costs about as much as ANEES drifting from 3 to 4.
    """
    nees_terms = [math.log(v['anees'] / 3.0) ** 2 for v in summary.values()]
    nis_terms = [math.log(x) ** 2 for v in summary.values() for x in v['nis_per_dof'].values()]
    j = float(np.mean(nees_terms) + np.mean(nis_terms))
    if accuracy_weight and ref:
        j += accuracy_weight * float(np.mean(
            [math.log(summary[cid]['ate_median_m'] / ref[cid]['ate_median_m']) for cid in summary]))
    return j


class Tuner:
    def __init__(self, trials: list[Path], workers: int, accuracy_weight: float = 0.0):
        self.n = len(trials)
        self.pool = Pool(workers, initializer=_init, initargs=([str(t) for t in trials],))
        self.history: list[dict] = []
        self.accuracy_weight = accuracy_weight
        self.ref: dict | None = None   # summary at the starting point (accuracy reference)

    def evaluate(self, params: dict) -> tuple[float, dict]:
        per = self.pool.map(eval_trial, [(i, params) for i in range(self.n)])
        s = summarize(per)
        if self.ref is None:
            self.ref = s
        j = objective(s, self.ref, self.accuracy_weight)
        self.history.append({'params': dict(params), 'J': j})
        return j, s


def tune(sweep_dir: Path, workers: int = 12, passes: int = 6, fixed: dict | None = None,
         name: str = 'tuning_result', accuracy_weight: float = 0.0) -> dict:
    """Coordinate search over PARAMS; keys given in ``fixed`` are held at those values."""
    fixed = dict(fixed or {})
    trials = sorted(p for p in sweep_dir.iterdir() if (p / c.DONE_FILE).exists())
    if not trials:
        raise FileNotFoundError(f'no DONE trials in {sweep_dir}')
    cfgs = load_runner_configs(ids=['enc_cv', 'enc_cmd'])
    start = {}
    for key, fallback in PARAMS:   # start from the configured values (fallback if 0)
        if key in fixed:
            start[key] = float(fixed[key])
            continue
        parts = key.split('.')
        if parts[1] == 'noise':
            v = float(cfgs['enc_cv'].noise.get(parts[2], 0.0))
        else:
            v = float(cfgs['enc_' + parts[2]].process_params.get(parts[3], 0.0))
        start[key] = v if v > 0 else fallback
    tuner = Tuner(trials, workers, accuracy_weight)
    t_start = time.monotonic()
    best = dict(start)
    j_best, s_best = tuner.evaluate(best)
    initial = {'J': j_best, 'params': dict(best), 'summary': s_best}
    print(f'initial J = {j_best:.3f}  ({len(trials)} trials)', flush=True)
    for p, factors in enumerate(factor_schedule(passes)):
        for key, _ in PARAMS:
            if key in fixed:
                continue
            for f in factors:
                cand = dict(best)
                cand[key] = best[key] * f
                j, s = tuner.evaluate(cand)
                if j < j_best - 1e-6:
                    j_best, s_best, best = j, s, cand
            print(f'pass {p + 1} {key.split(".", 1)[1]:28s} = {best[key]:.3g}   J = {j_best:.3f}'
                  f'   [{(time.monotonic() - t_start) / 60:.1f} min]', flush=True)
    tuner.pool.close()
    result = {
        'sweep_dir': str(sweep_dir), 'trials': [t.name for t in trials],
        'objective': 'mean_c log(ANEES/3)^2 + mean_{c,u} log(NIS/dof)^2'
                     + (f' + {accuracy_weight} * mean_c log(ATE/ATE_start)' if accuracy_weight else ''),
        'fixed': fixed,
        'initial': initial,
        'final': {'J': j_best, 'params': {k: float(f'{v:.3g}') for k, v in best.items()},
                  'summary': s_best},
        'n_evaluations': len(tuner.history),
        'wall_min': round((time.monotonic() - t_start) / 60, 1),
    }
    (sweep_dir / f'{name}.yaml').write_text(yaml.safe_dump(result, sort_keys=False))
    pd.DataFrame([{**h['params'], 'J': h['J']} for h in tuner.history]).to_csv(
        sweep_dir / f'{name}_history.csv', index=False)
    return result


def _table(summary: dict) -> str:
    rows = []
    for cid, v in summary.items():
        rows.append({'config': cid, 'ANEES': v['anees'], 'NIS/dof enc': v['nis_per_dof'].get('encoders'),
                     'NIS/dof imu': v['nis_per_dof'].get('imu'), 'ATE med (m)': v['ate_median_m'],
                     'heading med (deg)': v.get('heading_median_deg')})
    return pd.DataFrame(rows).set_index('config').to_string(float_format=lambda x: f'{x:.3g}')


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description='Tune shared noise parameters for consistency.')
    ap.add_argument('sweep_dir')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--passes', type=int, default=6, help='wide passes = passes - 2, then 2 fine')
    ap.add_argument('--fix', action='append', default=[], metavar='KEY=VALUE',
                    help='hold a parameter at a value (e.g. measured sensor noise)')
    ap.add_argument('--name', default='tuning_result', help='output file stem')
    ap.add_argument('--accuracy-weight', type=float, default=0.0)
    a = ap.parse_args(argv)
    fixed = {k: float(v) for k, v in (s.split('=', 1) for s in a.fix)}
    r = tune(Path(a.sweep_dir).expanduser(), a.workers, a.passes, fixed, a.name,
             a.accuracy_weight)
    print('\nbefore (J = %.3f):\n%s' % (r['initial']['J'], _table(r['initial']['summary'])))
    print('\nafter  (J = %.3f):\n%s' % (r['final']['J'], _table(r['final']['summary'])))
    print('\nfrozen values:')
    for k, v in r['final']['params'].items():
        print(f'  {k}: {v}')


if __name__ == '__main__':
    main()
