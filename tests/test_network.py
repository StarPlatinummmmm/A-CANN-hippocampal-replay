"""Independent one-step comparisons with the update equations."""

import brainpy.math as bm
import numpy as np
from numpy.testing import assert_allclose

from network import DT, N, ReplayField, ReplayRing


def test_ring_incoming_drive_and_rectification():
    bm.set_dt(DT)
    ring = ReplayRing()
    rng = np.random.default_rng(31)
    u = rng.uniform(0, 0.2, N)
    v = rng.uniform(0, 0.05, N)
    inp = rng.uniform(-1, 1, N)
    noise = rng.uniform(-0.01, 0.01, N)
    ring.u.value = bm.asarray(u)
    ring.v.value = bm.asarray(v)
    ring.advance(bm.asarray(inp), 3.0, bm.asarray(noise))
    # Direct dense summation, independent of the FFT used in the model.
    distance = np.abs(np.subtract.outer(np.arange(N), np.arange(N)))
    distance = np.minimum(distance, N - distance) * (2 * np.pi / N)
    weights = 4 * np.exp(-0.5 * (distance / 0.4) ** 2) / (0.4 * np.sqrt(2 * np.pi))
    r = u**2 / (1 + 20 * np.sum(u**2))
    expected = np.maximum(0, u + DT * (-u + weights @ r + inp - v))
    assert_allclose(ring.u.value, expected, atol=1e-6)
    assert_allclose(
        ring.v.value, v + DT * (-v + 3 / 48 * u) / 48 + noise * u, atol=1e-7
    )
    assert_allclose(
        ring.r.value, expected**2 / (1 + 20 * np.sum(expected**2)), atol=1e-7
    )


def test_field_impulse_and_adaptation():
    bm.set_dt(DT)
    field = ReplayField(0.5, 0.0, sigma_u=0.0)
    initial = np.zeros((100, 100))
    initial[93, 2] = 1.0
    field.u.value = bm.asarray(initial)
    field.step(30)
    d = np.minimum(np.arange(100), 100 - np.arange(100)) * 2 * np.pi / 100
    kernel = (
        4
        * np.exp(-0.5 * (d[:, None] ** 2 + d[None, :] ** 2) / 0.2**2)
        / (0.2 * np.sqrt(2 * np.pi))
    )
    expected = initial + DT * (np.roll(kernel, (93, 2), axis=(0, 1)) / 1.1 - initial)
    assert_allclose(field.u.value, expected, atol=1e-6)
    assert_allclose(field.v.value, DT * 0.025 * expected / 20, atol=1e-8)
    assert_allclose(field.r.value, initial / 1.1, atol=1e-7)
    assert_allclose(
        field.cue,
        np.roll(kernel, (50, 50), axis=(0, 1)) ** 0.5 * 10 / np.sqrt(kernel[0, 0]),
        atol=2e-5,
    )


def test_field_seed_and_reset():
    bm.set_dt(DT)
    field = ReplayField(0.0, 2.0)
    first = field.trace(111, 100)
    second = field.trace(112, 100)
    assert not np.allclose(first, second)
    assert_allclose(first, field.trace(111, 100))


def test_ring_reuse():
    bm.set_dt(DT)
    model = ReplayRing()

    def run():
        return model.simulate(
            np.zeros(64),
            np.full(64, 0.19),
            2.0,
            np.random.default_rng(4),
            sigma_m=0.1,
            sigma_u=0.01,
        )

    for x, y in zip(run(), run()):
        assert np.isfinite(x).all()
        assert_allclose(x, y)


def test_tracking_profile_matches_direct_stimulation():
    from geometry import RingTracking

    bm.set_dt(DT)
    ring = ReplayRing()
    track = RingTracking(ring, np.pi - 0.01, 0.01, DT, 128)
    track.get_data()
    assert track.positions[0] > 0 > track.positions[-1]
    strength = np.full(128, 0.005)
    noise = {"sigma_u": 0.01, "sigma_m": 0.01, "cue_noise": 0.001}
    for seed in (10, 11):
        direct = ring.simulate(
            track.positions, strength, 2.0, np.random.default_rng(seed), **noise
        )
        reused = ring.simulate_profile(
            track.data, strength, 2.0, np.random.default_rng(seed), **noise
        )
        for a, b in zip(direct, reused):
            np.testing.assert_array_equal(a, b)


def test_drift_scan_matches_full_rate_readout():
    bm.set_dt(DT)
    ring = ReplayRing(tau=3.)
    on = np.arange(512) < 200
    profile = np.asarray(ring.get_stimulus_by_pos(0.0))
    current = (0.19 * on).astype(np.float32)[:, None] * profile
    noise = np.random.default_rng(0).standard_normal(current.shape, dtype=np.float32)
    current += (0.02 * on).astype(np.float32)[:, None] * noise
    gains = (0., 2.3, 0.)
    for gain, center in zip(gains, ring.drift_centers(current, gains), strict=True):
        _, expected, _ = ring.simulate(
            np.zeros(len(on)), 0.19 * on, gain, np.random.default_rng(0), cue_noise=0.02 * on
        )
        assert_allclose(center, expected, atol=1e-6)
