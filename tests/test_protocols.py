"""Regression checks for the figure coordinates, readouts and simulation protocols."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from geometry import linear_cue, minimum_image
from phase_grid import check_coordinates, published_slices, read_grid, trace_at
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
    assert_allclose(
        linear_cue(initial, speed, 0.1, count), expected, atol=1e-12, rtol=0
    )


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
