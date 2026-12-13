"""Trajectory loading / expansion tests and command-noise tests (pure)."""
import math

import numpy as np
import pytest

from eskf_sim.command_noise import derive_seeds, noisy_command
from eskf_sim.trajectory import library_dir, load_trajectory, parse_trajectory


def test_library_loads_and_respects_limits():
    names = sorted(p.stem for p in library_dir().glob('*.yaml'))
    assert names == ['figure8', 'lab4_70s', 'spin_heavy', 'square_1m', 'stop_and_go', 'straight']
    for p in library_dir().glob('*.yaml'):
        t = load_trajectory(p)
        assert t.name == p.stem and t.duration > 0 and len(t.sha256) == 64
        assert all(abs(s.v) <= 0.26 and abs(s.w) <= 1.82 for s in t.segments)
        # segments are contiguous
        assert all(math.isclose(a.t1, b.t0) for a, b in zip(t.segments, t.segments[1:]))


def test_lab4_pattern_is_exact():
    t = load_trajectory(library_dir() / 'lab4_70s.yaml')
    assert t.duration == pytest.approx(71.0)
    assert [(s.v, s.w) for s in t.segments][4] == (0.15, -0.4)


def test_square_expansion_and_turn_sign():
    t = load_trajectory(library_dir() / 'square_1m.yaml')
    assert len(t.segments) == 1 + 8 + 1
    edge, turn = t.segments[1], t.segments[2]
    assert edge.duration == pytest.approx(1.0 / 0.15)
    assert turn.duration == pytest.approx((math.pi / 2) / 0.4) and turn.w == pytest.approx(0.4)
    f8 = load_trajectory(library_dir() / 'figure8.yaml')
    assert f8.segments[2].w == pytest.approx(-0.5)
    assert f8.segments[2].duration == pytest.approx(2 * math.pi / 0.5)


def test_command_at():
    t = parse_trajectory({'segments': [{'duration': 1.0, 'v': 0.1}, {'duration': 2.0, 'w': 0.3}]})
    assert t.command_at(-0.1) is None
    assert t.command_at(0.5)[0] == 0
    assert t.command_at(1.0)[0] == 1
    assert t.command_at(3.0) is None
    assert t.path_length() == pytest.approx(0.1)


@pytest.mark.parametrize('doc,err', [
    ({'segments': []}, 'no segments'),
    ({'segments': [{'duration': 1.0, 'v': 0.5}]}, 'exceeds'),
    ({'segments': [{'turn_deg': 90}]}, 'non-zero w'),
    ({'segments': [{'v': 0.1}]}, 'needs one of'),
    ({'segments': [{'repeat': 0, 'segments': [{'duration': 1}]}]}, 'repeat'),
])
def test_invalid_trajectories(doc, err):
    with pytest.raises(ValueError, match=err):
        parse_trajectory(doc)


def test_noisy_command_clip_symmetric_and_stopped():
    rng = np.random.default_rng(0)
    assert noisy_command(-1.0, -5.0, rng, 0.0, 0.0) == (-0.26, -1.82)   # negative clipped too
    assert noisy_command(0.0, 0.0, rng, 0.1, 0.1) == (0.0, 0.0)         # parked: no jitter
    v, w = noisy_command(0.0, 0.0, rng, 0.1, 0.1, noise_when_stopped=True)
    assert (v, w) != (0.0, 0.0)


def test_noisy_command_seeded_and_unbiased():
    a = [noisy_command(0.2, 0.5, np.random.default_rng(3), 0.01, 0.02) for _ in range(3)]
    assert a[0] == a[1] == a[2]
    rng = np.random.default_rng(4)
    s = np.array([noisy_command(0.2, 0.5, rng, 0.01, 0.02) for _ in range(20000)])
    assert s.mean(0) == pytest.approx([0.2, 0.5], abs=1e-3)
    assert s.std(0) == pytest.approx([0.01, 0.02], rel=0.03)


def test_derive_seeds_independent_and_stable():
    s = derive_seeds(1003)
    assert s == derive_seeds(1003) and len(set(s)) == 3
    assert s != derive_seeds(1004)
