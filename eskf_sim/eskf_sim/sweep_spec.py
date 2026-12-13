"""Sweep YAML -> list of trial specs (pure; no ROS, no processes).

Schema (see sweeps/*.yaml):

    name: pilot
    output_root: ~/eskf_runs            # trials go to <output_root>/<name>/<trial_dir_name>
    trajectories: [square_1m, figure8]
    seeds: {base: 1000, count: 5}       # or an explicit list: seeds: [1000, 1001]
    grid:                               # full factorial ...
      wheel_slip: [none, 0.12, 0.5]
      cmd_noise: [0.01]
    points:                             # ... and/or explicit physics points (union, de-duplicated)
      - {wheel_slip: 0.12, cmd_noise: 0.03}
    fixed: {rtf: 3.0, engine: dart, sensor_noise_scale: 1.0}
    offline_grid:                       # replayed for every trial
      - {enc_std: 0.0, imu_noise_scale: 1.0}
    replay_variants:                    # extra replays at the first offline point: tag -> overrides
      nocal: [common.init.gyro_bias_calibration=false, common.init.accel_bias_calibration=false]
    execution: {parallel: 3, retries: 1, domain_base: 40, overhead_s: 8}

``trial_params`` is the single definition of the parameter dict that names and hashes a
trial directory; trial_launch.py uses it too, so resume can trust ``param_hash``.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from eskf_odom import contracts as c

DEFAULT_FIXED = {'rtf': 3.0, 'engine': 'dart', 'sensor_noise_scale': 1.0}
DEFAULT_EXECUTION = {'parallel': 3, 'retries': 1, 'domain_base': 40, 'overhead_s': 8.0,
                     'timeout_margin_s': 60.0}


def parse_slip(value) -> float | None:
    if value is None or (isinstance(value, str) and value.lower() in ('none', '', 'null')):
        return None
    return float(value)


def trial_params(wheel_slip, cmd_noise, sensor_noise_scale=1.0, rtf=3.0, engine='dart') -> dict:
    """The parameter dict stored in metadata.yaml and hashed into the trial directory name."""
    slip = parse_slip(wheel_slip)
    return {'wheel_slip': slip if slip is not None else 0.0, 'cmd_noise': float(cmd_noise),
            'sensor_noise_scale': float(sensor_noise_scale), 'rtf': float(rtf),
            'engine': str(engine), 'wheel_slip_enabled': slip is not None}


@dataclass(frozen=True)
class TrialSpec:
    trajectory: str
    seed: int
    wheel_slip: float | None
    cmd_noise: float
    sensor_noise_scale: float
    rtf: float
    engine: str

    @property
    def params(self) -> dict:
        return trial_params(self.wheel_slip, self.cmd_noise, self.sensor_noise_scale,
                            self.rtf, self.engine)

    @property
    def name(self) -> str:
        return c.trial_dir_name(self.trajectory, self.params, self.seed)

    @property
    def param_hash(self) -> str:
        return c.param_hash({'trajectory': self.trajectory, 'seed': self.seed, **self.params})

    def launch_args(self, out_dir: Path) -> list[str]:
        slip = 'none' if self.wheel_slip is None else f'{self.wheel_slip:g}'
        return [f'out_dir:={out_dir}', f'trajectory:={self.trajectory}', f'seed:={self.seed}',
                f'wheel_slip:={slip}', f'cmd_noise:={self.cmd_noise:g}',
                f'sensor_noise_scale:={self.sensor_noise_scale:g}', f'rtf:={self.rtf:g}',
                f'engine:={self.engine}']


@dataclass
class Sweep:
    name: str
    output_root: Path
    trials: list[TrialSpec]
    offline_grid: list[dict]
    replay_variants: dict[str, list[str]]
    execution: dict
    source: dict = field(default_factory=dict)

    @property
    def sweep_dir(self) -> Path:
        return self.output_root / self.name


def _seeds(doc) -> list[int]:
    if isinstance(doc, dict):
        return list(range(int(doc['base']), int(doc['base']) + int(doc['count'])))
    return [int(s) for s in doc]


def _physics_points(doc: dict) -> list[dict]:
    pts = []
    grid = doc.get('grid') or {}
    if grid:
        keys = list(grid)
        for combo in itertools.product(*(grid[k] for k in keys)):
            pts.append(dict(zip(keys, combo)))
    pts += list(doc.get('points') or [])
    out, seen = [], set()
    for p in pts:
        unknown = set(p) - {'wheel_slip', 'cmd_noise', 'sensor_noise_scale'}
        if unknown:
            raise KeyError(f'unknown physics keys {sorted(unknown)}')
        key = (parse_slip(p.get('wheel_slip')), float(p.get('cmd_noise', 0.0)),
               float(p.get('sensor_noise_scale', 1.0)))
        if key not in seen:
            seen.add(key)
            out.append({'wheel_slip': key[0], 'cmd_noise': key[1], 'sensor_noise_scale': key[2]})
    if not out:
        raise ValueError('sweep has no physics points (grid/points)')
    return out


def parse_sweep(doc: dict, output_root: str | Path | None = None) -> Sweep:
    unknown = set(doc) - {'name', 'output_root', 'trajectories', 'seeds', 'grid', 'points',
                          'fixed', 'offline_grid', 'replay_variants', 'execution', 'description'}
    if unknown:
        raise KeyError(f'unknown sweep keys {sorted(unknown)}')
    fixed = {**DEFAULT_FIXED, **(doc.get('fixed') or {})}
    sns_fixed = fixed.pop('sensor_noise_scale')
    if set(fixed) - {'rtf', 'engine'}:
        raise KeyError(f'unknown fixed keys {sorted(set(fixed) - {"rtf", "engine"})}')
    trials = []
    for traj in doc['trajectories']:
        for p in _physics_points(doc):
            sns = p['sensor_noise_scale'] if 'sensor_noise_scale' in p else sns_fixed
            for s in _seeds(doc['seeds']):
                trials.append(TrialSpec(traj, s, p['wheel_slip'], p['cmd_noise'], sns,
                                        float(fixed['rtf']), str(fixed['engine'])))
    offline = [{'enc_std': float(o.get('enc_std', 0.0)),
                'imu_noise_scale': float(o.get('imu_noise_scale', 1.0))}
               for o in (doc.get('offline_grid') or [{}])]
    root = Path(output_root or doc.get('output_root', '~/eskf_runs')).expanduser()
    return Sweep(name=doc['name'], output_root=root, trials=trials, offline_grid=offline,
                 replay_variants={k: list(v) for k, v in (doc.get('replay_variants') or {}).items()},
                 execution={**DEFAULT_EXECUTION, **(doc.get('execution') or {})}, source=doc)


def sweep_library_dir() -> Path:
    here = Path(__file__).resolve().parent.parent / 'sweeps'
    if here.is_dir():
        return here
    from ament_index_python.packages import get_package_share_directory
    return Path(get_package_share_directory('eskf_sim')) / 'sweeps'


def load_sweep(name_or_path: str, output_root=None) -> Sweep:
    p = Path(name_or_path).expanduser()
    if not p.exists():
        p = sweep_library_dir() / (name_or_path if name_or_path.endswith('.yaml') else name_or_path + '.yaml')
    return parse_sweep(yaml.safe_load(p.read_text()), output_root)


def estimate_wall_s(sweep: Sweep, trajectory_total_s: dict[str, float]) -> float:
    """Rough wall time: per trial sim seconds / rtf + overhead, divided over the workers."""
    per = [trajectory_total_s[t.trajectory] / t.rtf + float(sweep.execution['overhead_s'])
           for t in sweep.trials]
    return sum(per) / max(1, int(sweep.execution['parallel']))
