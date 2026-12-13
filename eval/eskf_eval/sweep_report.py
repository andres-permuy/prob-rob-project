"""Sweep-level figures and tables from <sweep_dir>/metrics_all.csv.

    python -m eskf_eval.sweep_report <sweep_dir> [--out docs/results/<name>]

Figures (PNG, report style):
  S1_ate_vs_slip      ATE vs wheel slip; rows = process model, columns = trajectory
  S2_anees_vs_slip    ANEES vs wheel slip, same layout, ideal value 3 marked
  S3_heading_vs_slip  heading RMSE vs wheel slip
  S4_calibration      static IMU calibration on vs off (heading RMSE, IMU configs)
  S5_paired           per-trial paired log2 ATE ratios for the 7 planned comparisons (nominal)
  S6_sensor_noise     ATE vs offline-added encoder / IMU noise (nominal physics)
  S7_measured_vs_tuned  measured Q vs the consistency-tuned Q variant (ANEES, ATE, heading)
  S8_cmd_noise        ATE / heading / ANEES vs cmd_vel noise (slip 0.12)
  S9_lever_arm        reference-point check; needs report/lever_arm.csv from
                      eval/scripts/lever_arm.py (skipped if absent)
  F1_/F2_<traj>       trajectories and errors ±3σ of the median encimu_cmd nominal trial
Tables (markdown, printed and written to summary.md):
  nominal medians, paired effect sizes and the N they imply, sensor-noise and cmd-noise
  tables, the lever-arm table, and T1-T3 with bootstrap CIs and Holm-corrected tests.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm, wilcoxon  # noqa: E402

from eskf_odom import contracts as c  # noqa: E402

from . import style  # noqa: E402

SENSORS = ('enc', 'imu', 'encimu')
PROCESSES = ('cv', 'cmd')
NOMINAL = {'wheel_slip': 0.12, 'cmd_noise': 0.01}
BASE_GRID = 'enc0_imu1'
# 7 planned paired comparisons (plan §6): (label, A, B); ratio = A / B, < 1 means A better
PLANNED = (
    ('enc: cmd vs cv', 'enc_cmd', 'enc_cv'),
    ('imu: cmd vs cv', 'imu_cmd', 'imu_cv'),
    ('enc+imu: cmd vs cv', 'encimu_cmd', 'encimu_cv'),
    ('cv: enc+imu vs enc', 'encimu_cv', 'enc_cv'),
    ('cv: enc+imu vs imu', 'encimu_cv', 'imu_cv'),
    ('cmd: enc+imu vs enc', 'encimu_cmd', 'enc_cmd'),
    ('cmd: enc+imu vs imu', 'encimu_cmd', 'imu_cmd'),
)


def md_table(df: pd.DataFrame) -> str:
    """Markdown table (no tabulate dependency); floats to 3 significant digits."""
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return '–' if not np.isfinite(v) else f'{v:.3g}'
        return str(v)
    head = [df.index.name or ''] + [str(col) for col in df.columns]
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    for idx, row in df.iterrows():
        lines.append('| ' + ' | '.join([str(idx)] + [cell(v) for v in row.values]) + ' |')
    return '\n'.join(lines)


def load(sweep_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(sweep_dir / 'metrics_all.csv')
    df['slip'] = np.where(df.wheel_slip_enabled.astype(bool), df.wheel_slip, 0.0)
    return df


def _slip_axis(ax, slips):
    ax.set_xticks(range(len(slips)))
    ax.set_xticklabels([f'{s:g}' if s else 'off' for s in slips])


def _series_vs_slip(df: pd.DataFrame, metric: str, ylabel: str, title: str, out: Path,
                    log: bool = True, ref: float | None = None, ref_label: str = '') -> Path:
    style.apply()
    d = df[(df.grid == BASE_GRID) & np.isclose(df.cmd_noise, NOMINAL['cmd_noise'])]
    trajs = sorted(d.trajectory.unique())
    slips = sorted(d.slip.unique())
    xi = {s: i for i, s in enumerate(slips)}
    fig, axes = plt.subplots(2, len(trajs), figsize=(3.4 * len(trajs), 6.0), sharex=True,
                             sharey=True, squeeze=False)
    for r, proc in enumerate(PROCESSES):
        for k, traj in enumerate(trajs):
            ax = axes[r, k]
            if ref is not None:
                ax.axhline(ref, color=style.AXIS, lw=1.0, ls=(0, (2, 2)), zorder=1)
            series = [(f'{s}_{proc}', style.SENSOR_COLOR[s], style.SENSOR_LABEL[s], '-')
                      for s in SENSORS]
            if metric in ('ate_rmse_m', 'heading_rmse_deg', 'final_drift_pct'):
                series.append((c.BASELINE_ID, style.INK_2, '/odom', (0, (4, 2))))
            for j, (cid, color, label, ls) in enumerate(series):
                g = d[(d.config == cid) & (d.trajectory == traj)].groupby('slip')[metric]
                q = g.quantile([0.25, 0.5, 0.75]).unstack()
                if q.empty:
                    continue
                dodge = (j - (len(series) - 1) / 2) * 0.07   # keep IQR bars apart
                x = [xi[s] + dodge for s in q.index]
                ax.plot(x, q[0.5], color=color, lw=1.6, ls=ls, marker='o', ms=4.5,
                        label=label, zorder=4)
                ax.vlines(x, q[0.25], q[0.75], color=color, lw=1.0, alpha=0.6, zorder=3)
            if log:
                ax.set_yscale('log')
            if r == 0:
                ax.set_title(traj, loc='left')
            if k == 0:
                ax.set_ylabel(f'{style.PROCESS_LABEL[proc]}\n{ylabel}')
            if r == 1:
                ax.set_xlabel('wheel slip compliance')
            _slip_axis(ax, slips)
    h, lab = axes[0, 0].get_legend_handles_labels()
    if ref is not None:
        from matplotlib.lines import Line2D
        h.append(Line2D([], [], color=style.AXIS, lw=1.0, ls=(0, (2, 2))))
        lab.append(ref_label)
    fig.legend(h, lab, loc='upper center', ncol=len(h), bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(title, x=0.01, y=1.06, ha='left', fontsize=11)
    fig.text(0.01, 1.02, 'Median over seeds (dot), interquartile range (bar); '
             'cmd noise 0.01, no added sensor noise.', fontsize=8, color=style.INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_calibration(df: pd.DataFrame, out: Path) -> Path | None:
    nocal = BASE_GRID + '_nocal'
    if nocal not in set(df.grid):
        return None
    style.apply()
    d = df[df.grid.isin([BASE_GRID, nocal]) & np.isclose(df.cmd_noise, NOMINAL['cmd_noise'])]
    slips = sorted(d.slip.unique())
    xi = {s: i for i, s in enumerate(slips)}
    ids = [f'{s}_{p}' for p in PROCESSES for s in ('imu', 'encimu')]
    fig, axes = plt.subplots(1, len(ids), figsize=(3.0 * len(ids), 3.4), sharey=True)
    for ax, cid in zip(axes, ids):
        sensor, proc = c.parse_config_id(cid)
        color = style.SENSOR_COLOR[sensor]
        for grid, ls, mfc, label in ((BASE_GRID, '-', color, 'calibrated (parked 2 s)'),
                                     (nocal, (0, (3, 2)), style.SURFACE, 'not calibrated')):
            g = d[(d.config == cid) & (d.grid == grid)].groupby('slip')['heading_rmse_deg'].median()
            ax.plot([xi[s] for s in g.index], g.values, color=color, ls=ls, lw=1.6, marker='o',
                    ms=5, mfc=mfc, mec=color, label=label)
        ax.set_yscale('log')
        ax.set_title(f'{style.SENSOR_LABEL[sensor]}, {proc.upper()}', loc='left')
        ax.set_xlabel('wheel slip compliance')
        _slip_axis(ax, slips)
    axes[0].set_ylabel('heading RMSE (deg)')
    from matplotlib.lines import Line2D       # neutral proxies: colour = sensor set, set by panel
    h = [Line2D([], [], color=style.INK_2, lw=1.6, marker='o', ms=5),
         Line2D([], [], color=style.INK_2, lw=1.6, ls=(0, (3, 2)), marker='o', ms=5,
                mfc=style.SURFACE)]
    lab = ['calibrated (parked 2 s)', 'not calibrated']
    fig.legend(h, lab, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle('Static IMU calibration: heading error with and without it', x=0.01, y=1.17,
                 ha='left', fontsize=11)
    fig.text(0.01, 1.06, 'Median over all trajectories and seeds. Filled = calibrated, '
             'open = not.', fontsize=8, color=style.INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out)
    plt.close(fig)
    return out


def _nominal_pivot(df: pd.DataFrame, metric: str) -> pd.DataFrame | None:
    d = df[(df.grid == BASE_GRID) & np.isclose(df.slip, NOMINAL['wheel_slip'])
           & np.isclose(df.cmd_noise, NOMINAL['cmd_noise'])]
    piv = d.pivot_table(index='trial', columns='config', values=metric)
    if piv.empty or not set(c.CONFIG_IDS) <= set(piv.columns):
        return None
    return piv


def paired_table(df: pd.DataFrame, metric: str = 'ate_rmse_m') -> pd.DataFrame:
    piv = _nominal_pivot(df, metric)
    if piv is None:
        return pd.DataFrame({'note': ['no nominal-point trials in this sweep']})
    alpha = 0.05 / len(PLANNED)          # Holm worst case (first test)
    z = norm.ppf(1 - alpha / 2) + norm.ppf(0.8)
    rows = []
    for label, a, b in PLANNED:
        r = np.log2(piv[a] / piv[b]).dropna()
        dz = r.mean() / r.std(ddof=1) if len(r) > 2 and r.std(ddof=1) > 0 else np.nan
        try:
            p = wilcoxon(r).pvalue if len(r) >= 6 else np.nan
        except ValueError:
            p = np.nan
        # paired n for 80 % power at the Holm-strictest level; /0.955 for Wilcoxon (ARE)
        n_req = math.ceil((z / abs(dz)) ** 2 / 0.955) if dz and np.isfinite(dz) else np.nan
        rows.append({'comparison': label, 'n': len(r),
                     'median ratio A/B': 2 ** r.median(), 'frac A better': (r < 0).mean(),
                     'd_z': dz, 'wilcoxon p (uncorrected)': p, 'N for 80% power': n_req})
    return pd.DataFrame(rows).set_index('comparison')


def fig_paired(df: pd.DataFrame, out: Path) -> Path | None:
    piv = _nominal_pivot(df, 'ate_rmse_m')
    if piv is None:
        return None
    style.apply()
    ratios = [(label, np.log2(piv[a] / piv[b]).dropna()) for label, a, b in PLANNED]
    # comparisons against the diverging IMU-only CV filter live on a scale ~100x wider:
    # give them their own panel so the close calls stay readable
    big = [(lab, r) for lab, r in ratios if abs(r.median()) > 3]
    small = [(lab, r) for lab, r in ratios if abs(r.median()) <= 3]
    groups = [(g, t) for g, t in ((small, 'Close comparisons'),
                                  (big, 'Against IMU-only CV (which diverges)')) if g]
    fig, axes = plt.subplots(1, len(groups), figsize=(9.6, 3.9), squeeze=False,
                             gridspec_kw={'width_ratios': [len(g) + 1 for g, _ in groups]})
    rng = np.random.default_rng(0)
    for ax, (group, title) in zip(axes[0], groups):
        for i, (label, r) in enumerate(group):
            y = np.full(len(r), len(group) - 1 - i) + rng.uniform(-0.15, 0.15, len(r))
            ax.scatter(r, y, s=16, color=style.INK_2, alpha=0.55, lw=0, zorder=3)
            ax.plot([r.median()] * 2, [y.mean() - 0.3, y.mean() + 0.3], color=style.INK, lw=2.2,
                    zorder=4, solid_capstyle='butt')
        ax.axvline(0, color=style.AXIS, lw=1.0)
        ax.set_yticks(range(len(group)))
        ax.set_yticklabels([lab for lab, _ in group][::-1])
        ax.set_ylim(-0.6, len(group) - 0.4)
        ax.set_xlabel('log2( ATE of A / ATE of B )')
        ax.grid(axis='y', visible=False)
        ax.set_title(title, loc='left', fontsize=9)
    fig.suptitle('Planned paired comparisons at the nominal point', x=0.01, y=1.04, ha='left',
                 fontsize=11)
    fig.text(0.01, -0.07, 'Each dot is one trial (trajectory × seed); bar = median. Left of 0: '
             'A more accurate. Slip 0.12, cmd noise 0.01.', fontsize=8, color=style.INK_2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def nominal(df: pd.DataFrame, grid: str = BASE_GRID) -> pd.DataFrame:
    return df[(df.grid == grid) & np.isclose(df.slip, NOMINAL['wheel_slip'])
              & np.isclose(df.cmd_noise, NOMINAL['cmd_noise'])]


def _enc_imu_level(grid: str) -> tuple[float, float]:
    """'enc0.2_imu1' -> (0.2, 1.0)."""
    e, i = grid.split('_')[:2]
    return float(e[3:]), float(i[3:])


def fig_sensor_noise(df: pd.DataFrame, out: Path) -> Path | None:
    d = df[np.isclose(df.slip, NOMINAL['wheel_slip']) & np.isclose(df.cmd_noise, NOMINAL['cmd_noise'])
           & ~df.grid.str.contains('_nocal|_constuned')].copy()
    if d.grid.nunique() < 3:
        return None
    lv = d.grid.map(_enc_imu_level)
    d['enc_add'], d['imu_scale'] = [x[0] for x in lv], [x[1] for x in lv]
    style.apply()
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.0), sharey='row', squeeze=False)
    for r, proc in enumerate(PROCESSES):
        for k, (col, other, xlabel) in enumerate((
                ('enc_add', 'imu_scale', 'added encoder noise σ (rad/s)'),
                ('imu_scale', 'enc_add', 'IMU noise scale (× Gazebo σ)'))):
            ax = axes[r, k]
            base_other = 1.0 if other == 'imu_scale' else 0.0
            sub = d[np.isclose(d[other], base_other)]
            xs = sorted(sub[col].unique())
            for j, s in enumerate(SENSORS):
                g = sub[sub.config == f'{s}_{proc}'].groupby(col)['ate_rmse_m']
                q = g.quantile([0.25, 0.5, 0.75]).unstack().reindex(xs)
                x = np.arange(len(xs)) + (j - 1) * 0.07       # keep IQR bars apart
                ax.plot(x, q[0.5], color=style.SENSOR_COLOR[s], lw=1.6, marker='o', ms=4.5,
                        label=style.SENSOR_LABEL[s])
                ax.vlines(x, q[0.25], q[0.75], color=style.SENSOR_COLOR[s], lw=1.0, alpha=0.6)
            ax.set_xticks(range(len(xs)))
            ax.set_xticklabels([f'{v:g}' for v in xs])
            ax.set_yscale('log')
            if r == 1:
                ax.set_xlabel(xlabel)
            if k == 0:
                ax.set_ylabel(f'{style.PROCESS_LABEL[proc]}\nATE RMSE (m)')
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle('Sensitivity to added sensor noise (nominal physics)', x=0.01, y=1.07,
                 ha='left', fontsize=11)
    fig.text(0.01, 1.025, 'Noise added offline to the same recordings; the filter R follows '
             'it. Median over trajectories × seeds, IQR bars.', fontsize=8, color=style.INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_measured_vs_tuned(df: pd.DataFrame, out: Path) -> Path | None:
    alt = BASE_GRID + '_constuned'
    if alt not in set(df.grid):
        return None
    style.apply()
    a, b = nominal(df), nominal(df, alt)
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6), sharey=True)
    ids = list(c.CONFIG_IDS)
    from matplotlib.transforms import blended_transform_factory
    panels = (('anees', 'ANEES (ideal 3)', None), ('ate_rmse_m', 'ATE RMSE (m)', 1.0),
              ('heading_rmse_deg', 'heading RMSE (deg)', None))
    for ax, (col, xlabel, off_scale) in zip(axes, panels):
        if col == 'anees':
            ax.axvline(3.0, color=style.AXIS, lw=1.0, ls=(0, (2, 2)))
        for i, cid in enumerate(ids):
            y = len(ids) - 1 - i
            sensor, _ = c.parse_config_id(cid)
            color = style.SENSOR_COLOR[sensor]
            m1 = a[a.config == cid][col].median()
            m2 = b[b.config == cid][col].median()
            if off_scale is not None and min(m1, m2) > off_scale:
                ax.text(0.02, y, f'off scale: {m1:.3g} / {m2:.3g} (diverges)', fontsize=7.5,
                        color=style.INK_2, va='center',
                        transform=blended_transform_factory(ax.transAxes, ax.transData))
                continue
            ax.plot([m1, m2], [y, y], color=color, lw=1.2, alpha=0.6)
            ax.plot(m1, y, 'o', ms=7, color=color, label='measured noise (primary)' if i == 0 else None)
            ax.plot(m2, y, 'o', ms=7, mfc=style.SURFACE, mec=color, mew=1.6,
                    label='consistency-tuned Q' if i == 0 else None)
        if col == 'ate_rmse_m':           # narrow range: linear reads better than log here
            from matplotlib.ticker import MaxNLocator, StrMethodFormatter
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.xaxis.set_major_formatter(StrMethodFormatter('{x:.3f}'))
        else:
            ax.set_xscale('log')
        ax.set_xlabel(xlabel)
        ax.grid(axis='y', visible=False)
    axes[0].set_yticks(range(len(ids)))
    axes[0].set_yticklabels(ids[::-1])
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker='o', ls='', ms=7, color=style.INK_2),
         Line2D([], [], marker='o', ls='', ms=7, mfc=style.SURFACE, mec=style.INK_2, mew=1.6)]
    fig.legend(h, ['measured noise (primary)', 'consistency-tuned Q'], loc='upper center',
               ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle('Measured vs consistency-tuned process noise (nominal point, medians)', x=0.01,
                 y=1.1, ha='left', fontsize=11)
    fig.text(0.01, -0.04, 'Tuning Q until ANEES ≈ 3 buys honest covariances but costs heading '
             'accuracy for the IMU-aided filters.', fontsize=8, color=style.INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out)
    plt.close(fig)
    return out


def representative_trials(sweep_dir: Path, df: pd.DataFrame, out: Path) -> list[Path]:
    """Per trajectory, the nominal trial with the median encimu_cmd ATE: its F1/F2."""
    from .trial import evaluate_trial
    figs = []
    d = nominal(df)
    for traj, g in d[d.config == 'encimu_cmd'].groupby('trajectory'):
        g = g.sort_values('ate_rmse_m').reset_index(drop=True)
        trial = g.trial.iloc[len(g) // 2]
        _, made = evaluate_trial(sweep_dir / trial, BASE_GRID, plots=True)
        for f in made:
            dest = out / f'{f.stem.split("_")[0]}_{traj}.png'
            dest.write_bytes(f.read_bytes())
            figs.append(dest)
    return figs


def nominal_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df[(df.grid == BASE_GRID) & np.isclose(df.slip, NOMINAL['wheel_slip'])
           & np.isclose(df.cmd_noise, NOMINAL['cmd_noise'])]
    cols = ['ate_rmse_m', 'final_drift_pct', 'heading_rmse_deg', 'anees', 'pct_in_3sigma_all']
    t = d.groupby('config')[cols].median()
    return t.reindex([*c.CONFIG_IDS, c.BASELINE_ID])


def offline_noise_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df[np.isclose(df.slip, NOMINAL['wheel_slip']) & np.isclose(df.cmd_noise, NOMINAL['cmd_noise'])
           & ~df.grid.str.contains('_nocal|_constuned')]
    t = d.pivot_table(index='config', columns='grid', values='ate_rmse_m', aggfunc='median')
    # base first, then encoder steps, then IMU steps
    order = sorted(t.columns, key=lambda g: (_enc_imu_level(g)[1] != 1, _enc_imu_level(g)))
    return t.reindex(index=[*c.CONFIG_IDS, c.BASELINE_ID], columns=order)


def stats_section(df: pd.DataFrame) -> list[str]:
    from .stats import flag_stuck, friedman, planned_tests, summary_table
    d = nominal(df)
    if d.empty:
        return []
    stuck = df[(df.grid == BASE_GRID) & (df.config == c.BASELINE_ID)]
    n_stuck = int(flag_stuck(stuck).sum())
    fs, fp, fn = friedman(d)
    t1 = summary_table(d, {'ate_rmse_m': 'ATE RMSE (m)', 'final_drift_pct': 'final drift (%)',
                           'heading_rmse_deg': 'heading RMSE (deg)'})
    cons = d.copy()
    t2 = summary_table(cons, {'anees': 'ANEES', 'pct_nees_in_band': '% NEES in 95% band',
                              'pct_in_3sigma_all': '% inside ±3σ',
                              'nis_per_dof_encoders': 'NIS/dof enc', 'nis_per_dof_imu': 'NIS/dof imu'})
    return [
        f'\n## Statistics at the nominal point (N = {d.trial.nunique()} trials)\n',
        f'Trials flagged stuck (true path < 80 % of nominal), all physics points: {n_stuck} '
        f'of {stuck.trial.nunique()}.\n',
        f'Friedman test across the six configs (ATE, {fn} trials): χ² = {fs:.1f}, p = {fp:.2g}.\n',
        '### T1 Accuracy: median [95% BCa CI]\n', md_table(t1),
        '\n### T2 Consistency: median [95% BCa CI]\n', md_table(t2),
        '\n### T3 Planned paired comparisons (Wilcoxon on log ATE, Holm-corrected)\n',
        md_table(planned_tests(d)),
    ]


def _quartile_lines(ax, d, xcol, xs, metric, series):
    """Median line + dodged IQR bars per series over the categorical x values xs."""
    xi = {v: i for i, v in enumerate(xs)}
    for j, (cid, color, label, ls) in enumerate(series):
        q = d[d.config == cid].groupby(xcol)[metric].quantile([0.25, 0.5, 0.75]).unstack()
        if q.empty:
            continue
        dodge = (j - (len(series) - 1) / 2) * 0.06
        x = [xi[v] + dodge for v in q.index]
        ax.plot(x, q[0.5], color=color, lw=1.6, ls=ls, marker='o', ms=4.5, label=label, zorder=4)
        ax.vlines(x, q[0.25], q[0.75], color=color, lw=1.0, alpha=0.6, zorder=3)
    ax.set_xticks(range(len(xs)))


def _series(proc: str, odom: bool = True):
    s = [(f'{x}_{proc}', style.SENSOR_COLOR[x], style.SENSOR_LABEL[x], '-') for x in SENSORS]
    if odom:
        s.append((c.BASELINE_ID, style.INK_2, '/odom', (0, (4, 2))))
    return s


def fig_cmd_noise(df: pd.DataFrame, out: Path) -> Path | None:
    """ATE / heading / ANEES vs cmd_vel noise at nominal slip (seeds 1000-1009: equal N)."""
    d = df[(df.grid == BASE_GRID) & np.isclose(df.slip, NOMINAL['wheel_slip'])]
    d = d[d.seed < d.seed.min() + 10]
    levels = sorted(d.cmd_noise.unique())
    if len(levels) < 2:
        return None
    style.apply()
    rows = (('ate_rmse_m', 'ATE RMSE (m)', True), ('heading_rmse_deg', 'heading RMSE (deg)', True),
            ('anees', 'ANEES (ideal 3)', False))
    fig, axes = plt.subplots(len(rows), 2, figsize=(8.4, 8.0), sharex=True, sharey='row')
    for r, (metric, ylabel, odom) in enumerate(rows):
        for k, proc in enumerate(PROCESSES):
            ax = axes[r, k]
            if metric == 'anees':
                ax.axhline(3.0, color=style.AXIS, lw=1.0, ls=(0, (2, 2)), zorder=1)
            _quartile_lines(ax, d, 'cmd_noise', levels, metric, _series(proc, odom))
            ax.set_yscale('log')
            ax.set_xticklabels([f'{v:g}' for v in levels])
            if r == 0:
                ax.set_title(style.PROCESS_LABEL[proc], loc='left')
            if k == 0:
                ax.set_ylabel(ylabel)
            if r == len(rows) - 1:
                ax.set_xlabel('cmd_vel noise σ (m/s, rad/s)')
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=len(h), bbox_to_anchor=(0.5, 1.0))
    fig.suptitle('Sensitivity to command noise (slip 0.12)', x=0.01, y=1.05, ha='left', fontsize=11)
    fig.text(0.01, 1.02, 'The robot executes noisy commands; the CMD model sees the intended ones. '
             'Median over 3 trajectories × 10 seeds, IQR bars.', fontsize=8, color=style.INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out)
    plt.close(fig)
    return out


def cmd_noise_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df[(df.grid == BASE_GRID) & np.isclose(df.slip, NOMINAL['wheel_slip'])]
    d = d[d.seed < d.seed.min() + 10]
    t = d.pivot_table(index='config', columns='cmd_noise', values='ate_rmse_m', aggfunc='median')
    t.columns = [f'cmd {v:g}' for v in t.columns]
    return t.reindex([*c.CONFIG_IDS, c.BASELINE_ID])


def _lever_csv(sweep_dir: Path, out: Path) -> Path | None:
    for p in (out / 'lever_arm.csv', sweep_dir / 'report' / 'lever_arm.csv'):
        if p.exists():
            return p
    return None


def lever_table(lv: pd.DataFrame) -> pd.DataFrame:
    nom = lv[np.isclose(lv.slip.astype(float), NOMINAL['wheel_slip'])
             & np.isclose(lv.cmd_noise.astype(float), NOMINAL['cmd_noise'])]
    t = nom.groupby('config')[['ate_m', 'ate_lever_m', 'anees', 'anees_lever']].median()
    t.columns = ['ATE (m)', 'ATE, lever removed (m)', 'ANEES', 'ANEES, lever removed']
    return t.reindex([*c.CONFIG_IDS, c.BASELINE_ID])


def fig_lever(lv: pd.DataFrame, out: Path, d_cm: tuple[float, float] | None) -> Path:
    """Left: nominal ATE as scored vs with the calibrated lever arm removed.
    Right: lever-removed ATE vs slip, pooled over trajectories."""
    style.apply()
    lv = lv.copy()
    lv['slip_f'] = lv.slip.astype(float)
    lv['cmd_f'] = lv.cmd_noise.astype(float)
    fig = plt.figure(figsize=(11.0, 3.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1, 1])
    ax0 = fig.add_subplot(gs[0])
    nom = lv[np.isclose(lv.slip_f, NOMINAL['wheel_slip']) & np.isclose(lv.cmd_f, NOMINAL['cmd_noise'])]
    ids = [i for i in (*c.CONFIG_IDS, c.BASELINE_ID) if i != 'imu_cv']
    for i, cid in enumerate(ids):
        y = len(ids) - 1 - i
        sensor = c.parse_config_id(cid)[0] if cid != c.BASELINE_ID else None
        color = style.SENSOR_COLOR[sensor] if sensor else style.INK_2
        g = nom[nom.config == cid]
        m1, m2 = g.ate_m.median(), g.ate_lever_m.median()
        ax0.plot([m1, m2], [y, y], color=color, lw=1.2, alpha=0.6)
        ax0.plot(m1, y, 'o', ms=7, color=color)
        ax0.plot(m2, y, 'o', ms=7, mfc=style.SURFACE, mec=color, mew=1.6)
    ax0.set_yticks(range(len(ids)))
    ax0.set_yticklabels([('/odom' if i == c.BASELINE_ID else i) for i in ids][::-1])
    ax0.grid(axis='y', visible=False)
    from matplotlib.ticker import MaxNLocator
    ax0.xaxis.set_major_locator(MaxNLocator(5))
    ax0.set_xlabel('ATE RMSE (m), nominal point')
    ax0.set_title('As scored vs lever arm removed', loc='left', fontsize=9)
    d = lv[np.isclose(lv.cmd_f, NOMINAL['cmd_noise'])]
    slips = sorted(d.slip_f.unique())
    axes = [fig.add_subplot(gs[k], sharey=None) for k in (1, 2)]
    for ax, proc in zip(axes, PROCESSES):
        sub = d[d.config != 'imu_cv']
        _quartile_lines(ax, sub, 'slip_f', slips, 'ate_lever_m',
                        [s for s in _series(proc) if s[0] != 'imu_cv'])
        ax.set_yscale('log')
        _slip_axis(ax, slips)
        ax.set_xlabel('wheel slip compliance')
        ax.set_title(f'{style.PROCESS_LABEL[proc]}: lever arm removed', loc='left', fontsize=9)
    axes[1].sharey(axes[0])
    axes[0].set_ylabel('ATE RMSE (m)')
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker='o', ls='', ms=7, color=style.INK_2),
         Line2D([], [], marker='o', ls='', ms=7, mfc=style.SURFACE, mec=style.INK_2, mew=1.6)]
    h2, lab2 = axes[1].get_legend_handles_labels()      # CMD panel has all four series
    fig.legend(h + h2, ['as scored (base_footprint)', 'lever arm removed', *lab2],
               loc='upper center', ncol=6, bbox_to_anchor=(0.5, 1.02))
    dtxt = f' d = ({d_cm[0]:.2f}, {d_cm[1]:.2f}) cm in the body frame,' if d_cm else ''
    fig.suptitle('Reference-point check: a fixed lever arm between ground truth and the filters',
                 x=0.01, y=1.15, ha='left', fontsize=11)
    fig.text(0.01, 1.06, f'One{dtxt} calibrated on the tuning sweep only, applied to every main '
             'trial. IMU-only CV (metres) omitted.', fontsize=8, color=style.INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out)
    plt.close(fig)
    return out


def report(sweep_dir: Path, out: Path, representative: bool = True) -> str:
    df = load(sweep_dir)
    out.mkdir(parents=True, exist_ok=True)
    figs = [
        _series_vs_slip(df, 'ate_rmse_m', 'ATE RMSE (m)', 'Position error vs wheel slip',
                        out / 'S1_ate_vs_slip.png'),
        _series_vs_slip(df, 'anees', 'ANEES', 'Consistency vs wheel slip (ANEES, ideal = 3)',
                        out / 'S2_anees_vs_slip.png', ref=3.0, ref_label='ideal (3 dof)'),
        _series_vs_slip(df, 'heading_rmse_deg', 'heading RMSE (deg)', 'Heading error vs wheel slip',
                        out / 'S3_heading_vs_slip.png'),
        fig_calibration(df, out / 'S4_calibration.png'),
        fig_paired(df, out / 'S5_paired.png'),
        fig_sensor_noise(df, out / 'S6_sensor_noise.png'),
        fig_measured_vs_tuned(df, out / 'S7_measured_vs_tuned.png'),
        fig_cmd_noise(df, out / 'S8_cmd_noise.png'),
    ]
    lever_part = []
    lv_path = _lever_csv(sweep_dir, out)
    if lv_path is not None:
        lv = pd.read_csv(lv_path, dtype={'slip': str, 'cmd_noise': str})
        lv['slip'] = lv.slip.replace({'none': '0'})
        d_file = lv_path.parent / 'lever_arm_d.txt'
        d_cm = tuple(100 * float(x) for x in d_file.read_text().split()) if d_file.exists() else None
        figs.append(fig_lever(lv, out / 'S9_lever_arm.png', d_cm))
        lever_part = ['\n## Reference-point check (eval/scripts/lever_arm.py), nominal point\n',
                      md_table(lever_table(lv))]
    if representative:
        figs += representative_trials(sweep_dir, df, out)
    parts = [
        f'# Sweep summary: {sweep_dir.name}\n',
        f'{df.trial.nunique()} trials, {df.trajectory.nunique()} trajectories, '
        f'seeds {sorted(int(s) for s in df.seed.unique())}.\n',
        '## Nominal point (slip 0.12, cmd noise 0.01), medians over trajectories × seeds\n',
        md_table(nominal_table(df)),
        '\n## Planned paired comparisons (ATE), nominal point\n',
        md_table(paired_table(df)),
        '\n## Added sensor noise (offline), median ATE (m) at the nominal point\n',
        md_table(offline_noise_table(df)),
        '\n## Command noise (slip 0.12, seeds 1000-1009), median ATE (m)\n',
        md_table(cmd_noise_table(df)),
        *lever_part,
        *stats_section(df),
        '\n## Figures\n',
        *[f'![{f.stem}]({f.name})' for f in figs if f is not None],
    ]
    text = '\n'.join(parts) + '\n'
    (out / 'summary.md').write_text(text)
    return text


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description='Sweep-level figures and tables.')
    ap.add_argument('sweep_dir')
    ap.add_argument('--out', default=None)
    ap.add_argument('--no-representative', action='store_true')
    a = ap.parse_args(argv)
    sweep_dir = Path(a.sweep_dir).expanduser()
    out = Path(a.out) if a.out else sweep_dir / 'report'
    print(report(sweep_dir, out, representative=not a.no_representative))


if __name__ == '__main__':
    main()
