"""Regression checks for the figure coordinates, readouts and simulation protocols."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from geometry import field_blocks, linear_cue, minimum_image
from phase_grid import check_coordinates, published_slices, read_grid, trace_at
from protocols import LAGS, field_displacements, peak_offset, wrap
from source import REFERENCE, published
from supplements import current_step, perturbations, shuffle_by_animal


@pytest.mark.parametrize(
    ("initial", "speed", "arc"),
    [(-np.pi, 0.4 / 48 * 0.5, 2), (-np.pi / 3, 0.4 / 144 * 0.55, 2.5)],
)
def test_agent_cue_matches_protocol(initial, speed, arc):
    count = int(arc * np.pi / speed / 0.1)
    prescribed = initial + speed * 0.1 * np.arange(count)
    expected = minimum_image(prescribed[:, None])[:, 0]
    # Repeated time steps accumulate roundoff relative to the closed form.
    actual = linear_cue(initial, speed, 0.1, count)
    assert_allclose(actual, expected, atol=1e-11, rtol=0)
    delta = minimum_image(np.diff(actual)[:, None])[:, 0]
    assert_allclose(delta, speed * 0.1, atol=2e-15, rtol=0)


def test_source_coordinates_and_error_bars(tmp_path):
    published(tmp_path)
    physical = np.load(REFERENCE / "Alpha.npy")[::-1, ::-1]
    with np.load(tmp_path / "source.npz") as s:
        check_coordinates(physical, s)
        with pytest.raises(AssertionError):
            check_coordinates(physical[::-1], s)
    slices = published_slices(physical)
    assert_array_equal(slices["mu"], physical[11, 9::-1])
    assert_array_equal(slices["gamma"], physical[::-1, 6])


def test_refit_reproduces_phase_map():
    fitted = read_grid(REFERENCE / "refit.npz").mean(2)
    archived = np.load(REFERENCE / "Alpha.npy")[::-1, ::-1].mean(2)
    assert np.corrcoef(archived.ravel(), fitted.ravel())[0, 1] > 0.95
    assert abs(archived - fitted).mean() < 0.1


def test_compiled_field_accepts_different_parameters():
    a = trace_at(0, 0, 0)
    b = trace_at(0, 0, 10)
    assert a.shape == b.shape == (1200, 2)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert np.mean(np.diff(a[199:], axis=0) ** 2) > np.mean(
        np.diff(b[199:], axis=0) ** 2
    )
    assert_allclose(a, trace_at(0, 0, 0))


def test_current_step_order():
    time, _, rate = current_step()
    assert time.shape == (1000,)
    assert_allclose(rate[0], 1)
    assert np.all(np.diff(rate[-1]) < 0)


def test_shift_operator_against_dense_matrix():
    base, shifted, ratio = perturbations()
    p = np.zeros(100)
    p[[0, 1, -1]] = [0.5, 0.25, 0.25]
    for i, s in enumerate([2, 15]):
        first = np.fft.ifft(base).real
        first[s] -= 0.2
        assert_allclose(np.fft.fft(first), shifted[i], atol=1e-12)
    for s in [0, 25, 50, 75]:
        first = p.copy()
        first[s] -= 0.2
        matrix = np.stack([np.roll(first, k) for k in range(100)])
        mode = np.exp(2j * np.pi * np.arange(100) / 100)
        expected = abs((matrix @ mode)[0]) / abs(p @ mode)
        assert_allclose(expected, ratio[0, s])


def test_shuffle_keeps_animal_labels():
    pairs = np.array([[1, 5], [3, 5], [9, 1], [5, 1]])
    ids = np.array(["A", "A", "B", "B"])
    assert_allclose(shuffle_by_animal(pairs, ids), np.corrcoef(pairs.T)[0, 1])


def test_activity_keeps_steps_across_periodic_seam(monkeypatch):
    import protocols

    # Three snapshots 20 ms apart cross the seam in both directions.
    rates = np.zeros((1100, 1))
    center = np.zeros(len(rates))
    center[500::200] = [np.pi - 0.1, -np.pi + 0.1, np.pi - 0.2]
    monkeypatch.setattr(protocols, "offline", lambda *args, **kwargs: (rates, center))
    rows = protocols.activity_batch(None, 123)
    assert_allclose(rows[:, 0].reshape(30, 3), np.tile([0, 20, 30], (30, 1)))


def test_figure_preflight_reports_companions_together(tmp_path):
    from reproduce import missing_figure_inputs

    jobs = ("ring", "phase", "paired", "activity", "states")
    for job in jobs:
        (tmp_path / f"{job}.npz").touch()
    issues = list(missing_figure_inputs(tmp_path, jobs))
    assert len(issues) == 3
    for name, job in (
        ("regimes.npz", "phase"),
        ("offsets.npz", "phase"),
        ("paired.csv", "paired"),
        ("activity-seeds.csv", "activity"),
    ):
        assert any(name in issue and f"reproduce.py {job}" in issue for issue in issues)
        (tmp_path / name).touch()
    assert not list(missing_figure_inputs(tmp_path, jobs))


def test_peak_offset_requires_localised_activity():
    u, v = np.zeros((2, 128))
    v[-2] = 1
    with pytest.raises(ValueError):
        peak_offset(u, v)
    with pytest.raises(ValueError):
        peak_offset(u, np.zeros_like(v))
    u[0] = 1
    assert peak_offset(u, v) == 2
    with pytest.raises(ValueError):
        peak_offset(u, np.ones_like(v))


def test_torus_block_means_across_both_seams():
    # Cross +π and −π inside the first block, then keep moving at fixed speed.
    velocity = np.array([0.001, -0.0008])
    path = [np.pi - 0.05, -np.pi + 0.04] + np.arange(4900)[:, None] * velocity
    trace = wrap(path)
    expected = path.reshape(49, 100, 2).mean(axis=1)
    assert_allclose(field_blocks(trace), expected, atol=1e-12)
    assert_allclose(field_displacements(trace), LAGS * 100 * np.linalg.norm(velocity))
