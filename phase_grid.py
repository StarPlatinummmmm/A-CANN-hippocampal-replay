"""Generate and fit the Fig. 3 grid in physical order, gamma × mu × trial."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

MU = np.linspace(0.0, 1.0, 11)
GAMMA = np.linspace(0.0, 1.5, 21)
TRIALS = 10
BASE_SEED = 20261206


@lru_cache(maxsize=1)
def field():
    import brainpy.math as bm

    from network import DT, ReplayField

    bm.set_dt(DT)
    model = ReplayField(0.0, 0.0, tau_v=1.0, sigma_u=0.5)
    # Keep these scalars dynamic so that the compiled step is reused across conditions.
    model.m = bm.Variable(bm.asarray(1.0))
    model.sigma_m = bm.Variable(bm.asarray(0.0))
    return model


def trace_at(trial, i, j):
    """One trajectory at row i (noise) and column j (distance to threshold)."""
    import brainpy.math as bm

    model = field()
    gain = 1.0 - MU[j]
    model.m.value = bm.asarray(gain)
    model.sigma_m.value = bm.asarray(2 * np.sqrt(np.pi) * gain * model.a * GAMMA[i])
    seed = BASE_SEED + trial * len(MU) * len(GAMMA) + i * len(MU) + j
    return model.trace(seed, 1200)


def band(args):
    directory, trial, i = args
    path = directory / f"trial-{trial:02d}-gamma-{i:02d}.npy"
    row = [trace_at(trial, i, j) for j in range(len(MU))]
    traces = np.stack(row)
    if not np.isfinite(traces).all():
        raise ValueError(f"Nonfinite trace for {path.name}")
    np.save(path, traces)
    return path


def generate(directory, workers):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    jobs = [(directory, t, i) for t in range(TRIALS) for i in range(len(GAMMA))]
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        for n, path in enumerate(pool.map(band, jobs), 1):
            if n % 10 == 0:
                print(
                    f"{n}/{len(jobs)} bands integrated, last file {path.name}",
                    flush=True,
                )


def fit_trace(trace):
    """Author readout on symmetrised squared increments after the transient."""
    from levy import fit_levy

    delta = np.diff(trace[199:], axis=0)
    squared = np.sum(delta**2, axis=1)
    data = np.concatenate([squared, -squared]) * 1e7
    params, _ = fit_levy(data, beta=0, mu=0, sigma=2.3)
    return float(params.get()[0])


def fit_band(path):
    traces = np.load(path, allow_pickle=False)
    if traces.shape != (11, 1200, 2) or not np.isfinite(traces).all():
        raise ValueError(f"Expected 11 finite centre traces in {path}")
    return [fit_trace(x) for x in traces]


def refit(directory, workers):
    paths = [
        directory / f"trial-{t:02d}-gamma-{i:02d}.npy"
        for t in range(TRIALS)
        for i in range(len(GAMMA))
    ]
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn")
    ) as pool:
        values = []
        for row in pool.map(fit_band, paths):
            values.append(row)
            if len(values) % len(GAMMA) == 0:
                print(f"Fitted {len(values) // len(GAMMA)}/{TRIALS} grids", flush=True)
    stable = np.array(values).reshape(TRIALS, len(GAMMA), len(MU)).transpose(1, 2, 0)
    if not np.isfinite(stable).all() or not np.all((stable >= 0.5) & (stable <= 2.0)):
        raise ValueError("Invalid stable fit")
    np.savez_compressed(
        directory.parent / "refit.npz", stable=stable, mu=MU, gamma=GAMMA
    )


def read_grid(path):
    with np.load(path) as fit:
        if not np.array_equal(fit["mu"], MU) or not np.array_equal(fit["gamma"], GAMMA):
            raise ValueError("Unexpected parameter coordinates")
        stable = fit["stable"]
    if stable.shape != (21, 11, 10) or not np.isfinite(stable).all():
        raise ValueError("Expected ten independent fits per grid point")
    return 1 + (2 - stable) / 1.5


def published_slices(physical):
    """Recover the notebook's cropped slices without assigning its labels to physical coordinates."""
    stored = physical[::-1, ::-1]
    return {"mu": stored[9, 1:], "gamma": stored[:, 4]}


def check_coordinates(physical, tables):
    """Check the actual data behind both published slices, including error bars."""
    for key, values in published_slices(physical).items():
        expected = np.column_stack([values.mean(1), values.std(1)])
        np.testing.assert_allclose(expected, tables[key][:, 1:], atol=1e-7)


def recompute(out, workers, fit_only=False):
    try:
        from levy import fit_levy
    except ImportError as exc:
        raise SystemExit(
            "Install the optional PyLevy package as described in REPRODUCIBILITY.md"
        ) from exc
    if not callable(fit_levy):
        raise TypeError("PyLevy fit_levy is required")
    directory = out / "grid"
    if not fit_only:
        generate(directory, workers)
    refit(directory, workers)
