"""Trajectory YAML loading, validation and expansion (pure; no ROS).

Schema::

    name: square_1m
    rate_hz: 50            # /cmd_vel publish rate (TwistStamped), segment switching on sim time
    settle_s: 3.0          # parked before the 'start' event (spawn settling + IMU calibration window)
    tail_s: 2.0            # zero command after the last segment, before the player exits
    limits: {v_max: 0.26, w_max: 1.82}     # waffle_pi
    segments:
      - {label: parked, duration: 1.0, v: 0.0, w: 0.0}
      - repeat: 4
        segments:
          - {label: edge, distance: 1.0, v: 0.15}          # duration = distance / |v|
          - {label: turn, turn_deg: 90, w: 0.4}            # duration = |angle| / |w|, sign from turn_deg

Derived from the segment table in prob-rob-lab ``drive_pattern.py`` (MIT); see THIRD_PARTY.md.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml

DEFAULT_LIMITS = {'v_max': 0.26, 'w_max': 1.82}


@dataclass(frozen=True)
class Segment:
    label: str
    t0: float          # seconds after the 'start' event
    duration: float
    v: float
    w: float

    @property
    def t1(self) -> float:
        return self.t0 + self.duration


@dataclass(frozen=True)
class Trajectory:
    name: str
    rate_hz: float
    settle_s: float
    tail_s: float
    segments: tuple[Segment, ...]
    sha256: str

    @property
    def duration(self) -> float:
        """Commanded part only (from 'start' to the end of the last segment)."""
        return self.segments[-1].t1 if self.segments else 0.0

    @property
    def total_s(self) -> float:
        return self.settle_s + self.duration + self.tail_s

    def command_at(self, t: float) -> tuple[int, Segment] | None:
        """(index, segment) active at time t after start, or None after the last segment."""
        if t < 0:
            return None
        for i, s in enumerate(self.segments):
            if t < s.t1:
                return i, s
        return None

    def path_length(self) -> float:
        return sum(abs(s.v) * s.duration for s in self.segments)


def _expand(items: Iterable[dict], limits: dict, out: list, t: float, where: str) -> float:
    for k, item in enumerate(items):
        loc = f'{where}[{k}]'
        if 'repeat' in item:
            n = int(item['repeat'])
            if n < 1 or 'segments' not in item:
                raise ValueError(f'{loc}: repeat needs a positive count and segments')
            for _ in range(n):
                t = _expand(item['segments'], limits, out, t, f'{loc}.segments')
            continue
        v = float(item.get('v', 0.0))
        w = float(item.get('w', 0.0))
        if 'turn_deg' in item:
            if w == 0.0:
                raise ValueError(f'{loc}: turn_deg needs a non-zero w')
            ang = math.radians(float(item['turn_deg']))
            duration = abs(ang) / abs(w)
            w = math.copysign(abs(w), ang)
        elif 'distance' in item:
            if v == 0.0:
                raise ValueError(f'{loc}: distance needs a non-zero v')
            duration = abs(float(item['distance'])) / abs(v)
        elif 'duration' in item:
            duration = float(item['duration'])
        else:
            raise ValueError(f'{loc}: needs one of duration / distance / turn_deg')
        if not duration > 0 or not math.isfinite(duration):
            raise ValueError(f'{loc}: duration must be positive, got {duration}')
        if abs(v) > limits['v_max'] + 1e-12 or abs(w) > limits['w_max'] + 1e-12:
            raise ValueError(f'{loc}: |v|={abs(v)} or |w|={abs(w)} exceeds limits {limits}')
        out.append(Segment(str(item.get('label', f'seg{len(out)}')), t, duration, v, w))
        t += duration
    return t


def parse_trajectory(doc: dict, sha256: str = '') -> Trajectory:
    limits = {**DEFAULT_LIMITS, **(doc.get('limits') or {})}
    segments: list[Segment] = []
    _expand(doc.get('segments') or [], limits, segments, 0.0, 'segments')
    if not segments:
        raise ValueError('trajectory has no segments')
    rate = float(doc.get('rate_hz', 50.0))
    settle, tail = float(doc.get('settle_s', 3.0)), float(doc.get('tail_s', 2.0))
    if rate <= 0 or settle < 0 or tail < 0:
        raise ValueError('rate_hz must be > 0, settle_s and tail_s >= 0')
    return Trajectory(name=str(doc.get('name', 'unnamed')), rate_hz=rate, settle_s=settle,
                      tail_s=tail, segments=tuple(segments), sha256=sha256)


def load_trajectory(path: str | Path) -> Trajectory:
    text = Path(path).read_text()
    return parse_trajectory(yaml.safe_load(text), hashlib.sha256(text.encode()).hexdigest())


def library_dir() -> Path:
    """trajectories/ in the source tree (symlink/pip install) or the ament share directory."""
    src = Path(__file__).resolve().parents[1] / 'trajectories'
    if src.is_dir():
        return src
    from ament_index_python.packages import get_package_share_directory
    return Path(get_package_share_directory('eskf_sim')) / 'trajectories'


def resolve_trajectory(name_or_path: str) -> Path:
    p = Path(name_or_path)
    if p.suffix in ('.yaml', '.yml') and p.exists():
        return p
    cand = library_dir() / f'{name_or_path}.yaml'
    if not cand.exists():
        known = sorted(q.stem for q in library_dir().glob('*.yaml'))
        raise FileNotFoundError(f'unknown trajectory {name_or_path!r}; library: {known}')
    return cand
