"""Per-trial figures.

F1  trajectory overlay: two panels (CV | CMD); ground truth, /odom and the three sensor sets.
    Axes are fixed to the ground-truth extent so one diverging estimate cannot hide the rest;
    anything that leaves the frame is named in the panel with its final error.
F2  error vs time with the filter's +-3 sigma band: rows = configs, columns = x, y, heading.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eskf_odom import contracts as c  # noqa: E402

from . import style  # noqa: E402

SENSORS = ('enc', 'imu', 'encimu')
PROCESSES = ('cv', 'cmd')


def _frame(gt: pd.DataFrame, margin_frac: float = 0.25, min_margin: float = 0.25):
    x0, x1, y0, y1 = gt.x.min(), gt.x.max(), gt.y.min(), gt.y.max()
    m = max(min_margin, margin_frac * max(x1 - x0, y1 - y0))
    return x0 - m, x1 + m, y0 - m, y1 + m


def fig_trajectories(aligned: dict[str, pd.DataFrame], gt_win: pd.DataFrame, title: str,
                     out: Path) -> Path:
    style.apply()
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.6), sharex=True, sharey=True)
    xa, xb, ya, yb = _frame(gt_win)
    for ax, proc in zip(axes, PROCESSES):
        ax.plot(gt_win.x, gt_win.y, **style.GT_STYLE)
        if c.BASELINE_ID in aligned:
            o = aligned[c.BASELINE_ID]
            ax.plot(o.x, o.y, **style.ODOM_STYLE)
        notes = []
        for s in SENSORS:
            cid = f'{s}_{proc}'
            if cid not in aligned:
                continue
            a = aligned[cid]
            ax.plot(a.x, a.y, color=style.SENSOR_COLOR[s], lw=style.SERIES_LW,
                    label=style.SENSOR_LABEL[s], zorder=6)
            outside = ((a.x < xa) | (a.x > xb) | (a.y < ya) | (a.y > yb)).any()
            if outside:
                fe = float(np.hypot(a.ex.iloc[-1], a.ey.iloc[-1]))
                notes.append(f'{style.SENSOR_LABEL[s]} leaves the frame (final error {fe:.1f} m)')
        ax.plot([0], [0], 'o', ms=6, mfc=style.SURFACE, mec=style.INK, mew=1.2, zorder=7)
        ax.set_title(style.PROCESS_LABEL[proc], loc='left')
        ax.set_xlim(xa, xb)
        ax.set_ylim(ya, yb)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('x (m)')
        if notes:
            ax.text(0.02, 0.02, '\n'.join(notes), transform=ax.transAxes, fontsize=7.5,
                    color=style.INK_2, va='bottom')
    axes[0].set_ylabel('y (m)')
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', ncol=len(h), bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(title, x=0.01, y=1.07, ha='left', fontsize=11)
    fig.text(0.01, 1.015, 'Start marked with a circle; frame anchored to the start pose.',
             fontsize=8, color=style.INK_2, ha='left')
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_errors(aligned: dict[str, pd.DataFrame], title: str, out: Path) -> Path:
    style.apply()
    ids = [cid for cid in c.CONFIG_IDS if cid in aligned]
    comps = (('ex', 'Pxx', 'x error (m)', 1.0), ('ey', 'Pyy', 'y error (m)', 1.0),
             ('eth', 'Ptt', 'heading error (deg)', 180.0 / np.pi))
    fig, axes = plt.subplots(len(ids), 3, figsize=(10.0, 1.55 * len(ids) + 0.6),
                             sharex=True, squeeze=False)
    for r, cid in enumerate(ids):
        a = aligned[cid]
        sensor, proc = c.parse_config_id(cid)
        t = a.t - a.t.iloc[0]
        for k, (e_col, p_col, lab, scale) in enumerate(comps):
            ax = axes[r, k]
            sig3 = 3.0 * np.sqrt(a[p_col]) * scale
            ax.fill_between(t, -sig3, sig3, color=style.BAND, lw=0)
            ax.axhline(0.0, color=style.AXIS, lw=0.8)
            ax.plot(t, a[e_col] * scale, color=style.SENSOR_COLOR[sensor], lw=1.1)
            lim = max(np.nanmax(np.abs(a[e_col] * scale)), np.nanmax(sig3[np.isfinite(sig3)]), 1e-6)
            ax.set_ylim(-1.1 * lim, 1.1 * lim)
            if r == 0:
                ax.set_title(lab, loc='left')
            if k == 0:
                ax.set_ylabel(f'{style.SENSOR_LABEL[sensor]}\n{proc.upper()}', rotation=0,
                              ha='right', va='center', color=style.INK)
    for ax in axes[-1]:
        ax.set_xlabel('time since start (s)')
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Patch(color=style.BAND, lw=0), Line2D([], [], color=style.INK_2, lw=1.1)]
    lab = ['±3σ (filter)', 'estimate − truth (colour = sensor set)']
    fig.legend(h, lab, loc='upper right', ncol=2, bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(title, x=0.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
