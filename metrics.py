"""Summarise regenerated data independently of the published model tables."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr


def correlation(x, y):
    r, p = pearsonr(x, y)
    return {"n": len(x), "r": r, "p": p}


def summarize(out: Path):
    with np.load(out / "ring.npz") as ring, np.load(out / "source.npz") as source:
        if not np.allclose(ring["gains"] / 48, source["speed"][:, 0]):
            raise ValueError("Speed curves use different adaptation grids")
        errors = ring["speeds"] - source["speed"][:, 1]
        drift_error = np.max(np.abs(errors))
    gain, seed, amp, beta = np.loadtxt(out / "paired.csv", delimiter=",", skiprows=1).T
    if not (
        len(np.unique(seed)) == len(seed) == 120
        and np.all(np.unique(gain, return_counts=True)[1] == 8)
    ):
        raise ValueError("Expected eight independent pairs at each of 15 strengths")
    with (
        np.load(out / "activity.npz") as activity,
        np.load(out / "states.npz") as field,
    ):
        report = {
            "speed_max_abs_error_rad_s": drift_error,
            "sweep_replay": correlation(amp, beta),
            "step_spikes": correlation(*activity["samples"][:, :2].T),
            "peak_separation_deg": activity["separation"].item(),
            "strong_mean_beta": field["exponents"][0].mean(),
            "moderate_mean_beta": field["exponents"][1].mean(),
            "strong_pooled_beta": pooled(field["distance"][0]),
            "moderate_pooled_beta": pooled(field["distance"][1]),
        }
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    (out / "simulation.json").write_text(text + "\n")


def pooled(distance):
    """Slope after pooling displacements across all 10 trials at each lag."""
    lags = np.arange(1, distance.shape[1] + 1)
    return np.polyfit(np.log(lags), np.log(distance.mean(0)), 1)[0]
