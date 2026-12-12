"""Analysis checks with known inputs and published paired observations."""

import json

import numpy as np
from numpy.testing import assert_allclose

from geometry import minimum_image
from protocols import amplitude, gamma_profiles, replay_exponent, wrap
from source import phase, published
from spectral import spectrum


def test_periodic_geometry():
    points = np.array([[3.8, -4.0], [-2.0, 2.0]])
    assert_allclose(minimum_image(points), wrap(points))
    assert minimum_image(np.empty((0, 1))).shape == (0, 1)


def test_uniform_motion_across_seam():
    x = wrap(0.02 * np.arange(10000))
    assert_allclose(replay_exponent(x), 1.0, atol=1e-6)


def test_sweep_amplitude():
    period = 4000
    offset = np.sin(np.arange(5 * period) * 2 * np.pi / period)
    expected = 2 * np.exp(-0.5 * (2 * np.pi * 200 / period) ** 2)
    assert_allclose(amplitude(offset), expected, atol=0.001)


def test_antiphase_and_peak_origin():
    drive = np.cos(2 * np.pi * np.arange(5000) / 25)
    phase_deg, curves, separation = gamma_profiles(drive, -drive, drive)
    assert abs(separation - 180) < 360 / 19
    assert_allclose(phase_deg[curves[1].argmax()], 180)


def test_source_data(tmp_path):
    published(tmp_path)
    report = json.loads((tmp_path / "source.json").read_text())
    assert [report[k]["n"] for k in ("model", "sessions", "animals", "sleep")] == [
        120,
        53,
        9,
        53,
    ]
    assert_allclose(report["sessions"]["r"], 0.49926010046)
    assert_allclose(report["model"]["r"], 0.77442202845)
    assert_allclose(report["animals"]["paired_p"], 0.02734375)
    assert_allclose(report["sleep"]["means"], [0.76366837, 0.68675446])
    with np.load(tmp_path / "source.npz") as d:
        assert d["activity"].shape == (53, 6)
        assert all(np.isfinite(x).all() for x in d.values() if x.dtype.kind == "f")


def test_phase_axes_and_generators(tmp_path):
    published(tmp_path)
    phase(tmp_path)
    with np.load(tmp_path / "phase.npz") as d:
        assert d["index"].shape == (21, 11)
        assert d["index"][0, 0] < d["index"][-1, 0]
        assert d["index"][-1, 0] > d["index"][-1, -1]
        for k in ("quadratic", "alternating"):
            assert d[k].shape == (50, 50, 2)
            assert d[k].min() >= 0 and d[k].max() < 500
    assert spectrum(5)[0] < 1 < spectrum(50)[0]
