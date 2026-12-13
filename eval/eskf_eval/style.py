"""One visual system for every report figure (static PNG/PDF, light surface).

Colour encodes the *sensor set* and follows it in every figure; the process model is
separated by panel, never by colour. The three sensor hues are reference categorical slots
1-3 (validated all-pairs, so safe for overlapping trajectories). Ground truth is primary ink,
the /odom baseline is secondary ink, dashed.
"""
from __future__ import annotations

import matplotlib as mpl

SURFACE = '#ffffff'
INK = '#191919'
INK_2 = '#666666'
GRID = '#e7e7e7'
AXIS = '#c2c2c2'
BAND = '#e7e7e7'  # +-3 sigma fill

SENSOR_COLOR = {'enc': '#257de0', 'imu': '#f47230', 'encimu': '#00b894'}
SENSOR_LABEL = {'enc': 'Encoders', 'imu': 'IMU', 'encimu': 'Encoders + IMU'}
PROCESS_LABEL = {'cv': 'Constant-velocity model', 'cmd': 'Command-driven model'}
GT_STYLE = dict(color=INK, lw=1.6, label='Ground truth', zorder=5)
ODOM_STYLE = dict(color=INK_2, lw=1.2, ls=(0, (4, 2)), label='/odom (DiffDrive)', zorder=4)
SERIES_LW = 1.4


def apply() -> None:
    mpl.rcParams.update({
        'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
        'font.family': 'sans-serif',
        'font.sans-serif': ['Segoe UI', 'Helvetica', 'Arial', 'DejaVu Sans'],
        'font.size': 9, 'axes.titlesize': 10, 'axes.titleweight': 'normal',
        'axes.labelsize': 9, 'axes.labelcolor': INK_2, 'axes.titlecolor': INK,
        'axes.edgecolor': AXIS, 'axes.linewidth': 0.8,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
        'axes.axisbelow': True,
        'xtick.color': INK_2, 'ytick.color': INK_2, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
        'xtick.major.size': 0, 'ytick.major.size': 0,
        'legend.frameon': False, 'legend.fontsize': 8.5, 'text.color': INK,
        'lines.solid_capstyle': 'round', 'lines.dash_capstyle': 'round',
        'savefig.dpi': 200, 'savefig.bbox': 'tight',
    })
