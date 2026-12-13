"""Simulation protocols indexed by figure in the published paper."""

import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, hilbert
from scipy.stats import pearsonr

from geometry import RingTracking, field_blocks, minimum_image
from network import DT, TAU_V, WIDTH, ReplayField, ReplayRing

OUT = Path("results")
LAGS = np.arange(1, 20)


def wrap(angle):
    """Signed shortest displacement, in radians."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def slope(distances):
    return np.polyfit(np.log(LAGS), np.log(distances), 1)[0]


def replay_exponent(center):
    return slope([np.abs(wrap(np.diff(center[::lag]))).mean() for lag in LAGS])


def amplitude(offset):
    smoothed = gaussian_filter1d(offset, 200)
    peaks = find_peaks(smoothed, height=0)[0]
    troughs = find_peaks(-smoothed, height=0)[0]
    if not peaks.size or not troughs.size:
        raise ValueError("The tracking window does not contain both sweep directions.")
    return smoothed[peaks].mean() - smoothed[troughs].mean()


def offline(model, steps, gain, rng, *, cue=0.01, **noise):
    # Release the bump after a 50 ms cue.
    return model.simulate_profile(
        np.asarray(model.get_stimulus_by_pos(-3 * np.pi / 4)),
        cue * (np.arange(steps) * DT < 50),
        gain,
        rng,
        **noise,
    )[:2]


def paired():
    """Fig. 4. Pair independent navigation and replay runs at each gain."""
    model = ReplayRing()
    speed = WIDTH / 144 * 0.55
    steps = int(2.5 * np.pi / speed / DT)
    start = int(1.9 * np.pi / speed / DT)
    track = RingTracking(model, -np.pi / 3, speed, DT, steps)
    track.get_data()
    drive = np.full(steps, 0.005)
    noise = {"sigma_u": 0.01, "sigma_m": 0.01, "cue_noise": 0.001}
    rows = []
    examples = {}
    for i, gain in enumerate(np.linspace(2, 4, 15)):
        for j in range(8):
            seed = 2026 + 8 * i + j
            rng = np.random.default_rng(seed)
            rates, center, cue = model.simulate_profile(
                track.data, drive, float(gain), rng, **noise
            )
            extent = amplitude(wrap(center[start:] - cue[start:]))
            resting, replay = offline(model, 20500, float(gain), rng, **noise)
            rows.append((gain, seed, extent, replay_exponent(replay)))
            if j == 0 and i in (0, 14):
                examples[f"on_{i}"] = rates[start::10].copy()
                examples[f"off_{i}"] = resting[500::10].copy()
        print(
            f"gain {gain:.3f}, mean amplitude and exponent {np.mean(rows[-8:], axis=0)[2:]}",
            flush=True,
        )
    with (OUT / "paired.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["gain", "seed", "amplitude_rad", "exponent"])
        writer.writerows(rows)
    np.savez_compressed(OUT / "paired.npz", **examples, path=track.positions[start::10])
    print("Paired runs", pearsonr(*np.array(rows).T[2:]))


def ring():
    """Fig. 2. Release at three gains and measure steady drift separately."""
    model = ReplayRing()
    rng = np.random.default_rng(0)
    speed = WIDTH / model.tau_v * 0.5
    track = RingTracking(model, -np.pi, speed, DT, int(2 * np.pi / speed / DT))
    path = track.positions
    drive = np.full(len(path), 0.19)
    fixed = model.simulate(np.zeros_like(path), drive, 1.0, rng)[0][-1]
    fields = model.simulate(
        path + 0.5 * rng.standard_normal(len(path)), drive, 1.0, rng, cue_noise=0.01
    )[0][::100]
    rates = [
        offline(model, 2500, g, np.random.default_rng(123), cue=0.19, cue_noise=0.02)[
            0
        ][500:]
        for g in (0.0, 1.5, 3.5)
    ]
    steady = ReplayRing(tau=3.0)
    gains = np.linspace(0, 2.5, 26)
    speeds = []
    # Identical seed and cue across gains. Transfer only the decoded centres.
    cue_on = np.arange(155000) * DT < 500
    profile = np.asarray(steady.get_stimulus_by_pos(0.0))
    current = (0.19 * cue_on).astype(np.float32)[:, None] * profile
    noise = np.random.default_rng(0).standard_normal(current.shape, dtype=np.float32)
    current += (0.02 * cue_on).astype(np.float32)[:, None] * noise
    for center in steady.drift_centers(current, gains):
        # Convert the mean signed angular increment per dt to rad/s.
        speeds.append(abs(wrap(np.diff(center[80000:-1])).mean()) * 1000 / DT)
    print("Drift (rad/s)", np.round(speeds, 3))
    np.savez_compressed(
        OUT / "ring.npz",
        rates=rates,
        gains=gains,
        speeds=speeds,
        fixed=fixed,
        fields=fields,
    )


def field_displacements(trace):
    blocks = field_blocks(trace)
    return np.array(
        [
            np.linalg.norm(minimum_image(blocks[lag:] - blocks[:-lag]), axis=1).mean()
            for lag in LAGS
        ]
    )


def states():
    """Fig. 6. Vary adaptation at fixed multiplicative noise parameter gamma."""
    traces = []
    for mu in (0.0, 0.5):
        field = ReplayField(mu, 2.0)
        traces.append([field.trace(111 + i) for i in range(10)])
    distance = np.array(
        [[field_displacements(run) for run in state] for state in traces]
    )
    exponents = np.apply_along_axis(slope, -1, distance)
    print(
        "Strong and moderate adaptation", exponents.mean(axis=1), exponents.std(axis=1)
    )
    np.savez_compressed(
        OUT / "states.npz", traces=traces, distance=distance, exponents=exponents
    )


def gamma_profiles(rate, step, modulation):
    """Bin by analytic phase with zero at the input maximum."""
    phase = np.angle(hilbert(modulation)) % (2 * np.pi)
    edges = np.linspace(0, 2 * np.pi, 20)
    counts = np.histogram(phase, bins=edges)[0]
    curves = np.array(
        [
            np.histogram(phase, bins=edges, weights=x.astype(float))[0] / counts
            for x in (rate, step)
        ]
    )
    centers = (edges[1:] + edges[:-1]) / 2
    separation = abs(wrap(np.diff(centers[curves.argmax(axis=1)])[0]))
    return np.degrees(centers), curves, np.degrees(separation)


ACTIVITY_SEEDS = (123, 124, 125, 126, 127)
ACTIVITY_NOISE = {"sigma_m": 0.3, "sigma_u": 0.02}


def activity_batch(model, seed):
    """Compare the notebook's snapshot count with a matched window mean."""
    rng = np.random.default_rng(seed)
    control = np.random.default_rng([seed, 1])
    samples = []
    for trial in range(30):
        rates, center = offline(model, 50500, 1.2, rng, **ACTIVITY_NOISE)
        # Source samples the instantaneous rate at each 20 ms boundary.
        spikes = rng.poisson(rates[500::200] * 1000).sum(axis=1)
        step = np.r_[0, np.abs(wrap(np.diff(center[500::200])))] * 100
        # Independent control replaces the endpoint rate by the preceding
        # window mean with the same count scale. The first bin has no history.
        mean_rate = rates[500:].reshape(-1, 200, rates.shape[-1]).mean(axis=1)
        counts = np.r_[-1, control.poisson(mean_rate[:-1] * 1000).sum(axis=1)]
        rows = np.column_stack([step, spikes, np.full(len(step), trial), counts])
        samples.append(rows[step < 65])
    return np.concatenate(samples)


def activity():
    """Fig. 5. Relate motion to spikes and measure phase locking to slow gamma."""
    model = ReplayRing()
    batches = []
    for seed in ACTIVITY_SEEDS:
        batch = activity_batch(model, seed)
        print(seed, "Spikes and displacement", pearsonr(*batch[:, :2].T), flush=True)
        batches.append(np.column_stack([batch, np.full(len(batch), seed)]))
    samples = batches[0][:, :3]
    modulation = 0.05 * np.sin(2 * np.pi * np.arange(100500) * DT / 25)
    rates, center = offline(
        model,
        len(modulation),
        1.2,
        np.random.default_rng(42),
        modulation=modulation,
        **ACTIVITY_NOISE,
    )
    rate = gaussian_filter1d(rates[500:].sum(axis=1).reshape(-1, 10).mean(axis=1), 5)
    step = gaussian_filter1d(np.r_[0, np.abs(wrap(np.diff(center[500::10])))] * 100, 5)
    drive = modulation[500::10]
    phase, curves, separation = gamma_profiles(rate, step, drive)
    print("Gamma peak separation (degrees)", separation)
    np.savez_compressed(
        OUT / "activity.npz",
        samples=samples,
        batches=np.concatenate(batches),
        rate=rate,
        step=step,
        drive=drive,
        phase=phase,
        curves=curves,
        separation=separation,
    )


def peak_offset(u, v):
    """Shortest circular distance between two live, localised peaks."""
    if not (u.max() > 0 and v.max() > 0 and np.ptp(u) > 0 and np.ptp(v) > 0):
        raise ValueError("A peak offset requires two active, non-flat profiles.")
    distance = abs(int(u.argmax()) - int(v.argmax()))
    return min(distance, len(u) - distance)


def offsets():
    """Measure U–V separation 200 ms after release at fixed gains and seeds."""
    model = ReplayRing()
    # Retain the original spacing up to the last gain with a sustained bump
    # in all eight runs. Beyond it, residual current noise gives spurious peaks.
    gain = np.linspace(0.0, 10.0, 20)[1:14]
    seeds = np.arange(123, 131)
    values = np.empty((len(gain), len(seeds)))
    peak_u = np.empty_like(values)
    middle = len(gain) // 2
    profiles = []
    for i, g in enumerate(gain):
        for j, seed in enumerate(seeds):
            offline(
                model,
                2500,
                float(g),
                np.random.default_rng(seed),
                cue=0.19,
                cue_noise=0.02,
            )
            u, v = np.asarray(model.u), np.asarray(model.v)
            values[i, j] = peak_offset(u, v)
            peak_u[i, j] = u.max()
            if i == middle:
                profiles.append((u.copy(), v.copy()))

    # Show the run closest to the median offset at the middle gain.
    row = values[middle]
    example = np.argmin(np.abs(row - np.median(row)))
    u_profile, v_profile = profiles[example]
    print("U-V separation (sites)", values.mean(1))
    np.savez_compressed(
        OUT / "offsets.npz",
        gain=gain,
        adaptation=gain / TAU_V,
        seeds=seeds,
        offsets=values,
        peak_u=peak_u,
        u_profile=u_profile,
        v_profile=v_profile,
        profile_seed=seeds[example],
        profile_gain=gain[middle],
    )


def regimes():
    """Run the three marked grid locations with the same first-trial seeds."""
    from phase_grid import GAMMA, MU, trace_at

    indices = [(13, 1), (10, 6), (0, 8)]
    paths = np.stack([trace_at(0, i, j)[200:] for i, j in indices])
    coordinates = np.array([[MU[j], GAMMA[i]] for i, j in indices])
    if not np.isfinite(paths).all():
        raise ValueError("Nonfinite field trajectories")
    np.savez_compressed(OUT / "regimes.npz", paths=paths, coordinates=coordinates)
