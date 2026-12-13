"""Load eskf_configs.yaml into per-configuration RunnerConfig objects.

Overrides use dotted paths, e.g. ``{'common.noise.enc_std': 0.05}`` or the CLI form
``'common.noise.enc_std=0.05'`` (value parsed as YAML), applied before resolving.
A config entry may carry its own ``overrides:`` block (same nesting as ``common``).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

from ..contracts import CONFIG_IDS, SENSOR_SETS, parse_config_id

KNOWN_SENSORS = frozenset({'encoders', 'gyro', 'accel'})


@dataclass(frozen=True)
class RunnerConfig:
    config_id: str
    process: str                       # 'cv' | 'cmd'
    sensors: tuple[str, ...]
    robot: dict = field(default_factory=dict)
    init: dict = field(default_factory=dict)
    noise: dict = field(default_factory=dict)
    process_params: dict = field(default_factory=dict)
    timing: dict = field(default_factory=dict)


def default_config_path() -> Path:
    """Source tree (pip/editable/symlink install) first, then the ament share directory."""
    here = Path(__file__).resolve()
    for cand in (here.parents[2] / 'config' / 'eskf_configs.yaml',):
        if cand.exists():
            return cand
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory('eskf_odom')) / 'config' / 'eskf_configs.yaml'
    except Exception as exc:  # pragma: no cover - only without source tree and ROS
        raise FileNotFoundError('eskf_configs.yaml not found') from exc


def _deep_merge(base: dict, extra: Mapping) -> dict:
    out = copy.deepcopy(base)
    for k, v in extra.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def parse_overrides(items: Iterable[str] | Mapping[str, Any] | None) -> dict[str, Any]:
    if items is None:
        return {}
    if isinstance(items, Mapping):
        return dict(items)
    out = {}
    for item in items:
        key, sep, raw = item.partition('=')
        if not sep:
            raise ValueError(f'override {item!r} must look like a.b.c=value')
        out[key.strip()] = yaml.safe_load(raw)
    return out


def apply_overrides(doc: dict, overrides: Mapping[str, Any]) -> dict:
    doc = copy.deepcopy(doc)
    for dotted, value in overrides.items():
        node = doc
        *parents, leaf = dotted.split('.')
        for p in parents:
            if not isinstance(node.get(p), dict):
                raise KeyError(f'override path {dotted!r}: {p!r} is not a section')
            node = node[p]
        if leaf not in node:
            raise KeyError(f'override path {dotted!r}: unknown key {leaf!r}')
        node[leaf] = value
    return doc


def resolve(doc: Mapping, config_id: str) -> RunnerConfig:
    sensor_set, process = parse_config_id(config_id)
    spec = doc['configs'][config_id]
    common = _deep_merge(doc['common'], spec.get('overrides', {}) or {})
    sensors = tuple(spec['sensors'])
    if spec['process'] != process:
        raise ValueError(f'{config_id}: process {spec["process"]!r} does not match its id')
    unknown = set(sensors) - KNOWN_SENSORS
    if unknown:
        raise ValueError(f'{config_id}: unknown sensors {sorted(unknown)}')
    if set(sensors) != set(SENSOR_SETS[sensor_set]):
        raise ValueError(f'{config_id}: sensors {sensors} do not match id ({SENSOR_SETS[sensor_set]})')
    return RunnerConfig(
        config_id=config_id, process=process, sensors=sensors,
        robot=common['robot'], init=common['init'], noise=common['noise'],
        process_params=common['process'][process], timing=common['timing'])


def load_runner_configs(path: str | Path | None = None, overrides=None,
                        ids: Iterable[str] | None = None) -> dict[str, RunnerConfig]:
    doc = yaml.safe_load(Path(path or default_config_path()).read_text())
    doc = apply_overrides(doc, parse_overrides(overrides))
    ids = tuple(ids) if ids is not None else CONFIG_IDS
    return {cid: resolve(doc, cid) for cid in ids}
