"""Qualitative regression checks on generated results, independent of the plots."""

import csv
import json

import numpy as np
from scipy.stats import pearsonr

from metrics import summarize


def activity_results(out):
    with np.load(out / "activity.npz") as d:
        batches = d["batches"]
    records = []
    for seed in np.unique(batches[:, 4]):
        x, y, trial, mean_counts, _ = batches[batches[:, 4] == seed].T
        r, p = pearsonr(x, y)
        ok = mean_counts >= 0
        control = pearsonr(x[ok], mean_counts[ok]).statistic
        individual = [
            pearsonr(x[trial == i], y[trial == i]).statistic for i in np.unique(trial)
        ]
        records.append(
            {
                "seed": int(seed),
                "trials": len(individual),
                "steps": len(x),
                "r": r,
                "nominal_p": p,
                "negative_trials": int(np.sum(np.array(individual) < 0)),
                "mean_trial_r": np.mean(individual),
                "window_r": control,
            }
        )
    with (out / "activity-seeds.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return records


def evaluate(out):
    summarize(out)
    report = json.loads((out / "simulation.json").read_text())
    measurements = {}
    checks = {}
    with np.load(out / "ring.npz") as d:
        x = np.linspace(-np.pi, np.pi, d["rates"].shape[-1], endpoint=False)
        paths = np.unwrap(np.angle(d["rates"] @ np.exp(1j * x)))
        travel = np.abs(paths[:, -1] - paths[:, 0])
        measurements["release_displacements_rad"] = travel.tolist()
        checks["increasing_release_motion"] = bool(np.all(np.diff(travel) > 0))
        checks["drift_onset"] = bool(d["speeds"][0] < 0.01 and d["speeds"][-1] > 1)
    with np.load(out / "phase.npz") as d:
        grid = d["index"]
        archive = d["archive"]
        r = pearsonr(grid.ravel(), archive.ravel()).statistic
        mae = np.mean(abs(grid - archive))
        measurements["grid"] = {
            "correlation": r,
            "mae": mae,
            "conditions": int(grid.size),
        }
        checks["independent_grid"] = bool(
            grid.shape == (21, 11) and r > 0.95 and mae < 0.1
        )
        checks["spectral_scaling"] = bool(d["weak"][0] < 1 < d["strong"][0])

        def radius(key):
            return np.linalg.norm(d[key] - 250, axis=2).mean()

        checks["broader_sampling"] = bool(radius("alternating") > radius("quadratic"))
    with np.load(out / "offsets.npz") as d:
        u, v = d["u_profile"], d["v_profile"]
        i = np.flatnonzero(d["gain"] == d["profile_gain"]).item()
        j = np.flatnonzero(d["seeds"] == d["profile_seed"]).item()
        delta = abs(int(u.argmax()) - int(v.argmax()))
        separation = min(delta, len(u) - delta)
        measurements["offsets"] = {
            "runs": int(d["offsets"].size),
            "min_peak_u": float(d["peak_u"].min()),
            "max_m": float(d["adaptation"].max()),
            "profile_m": float(d["adaptation"][i]),
            "profile_seed": d["profile_seed"].item(),
            "profile_offset_sites": separation,
        }
        checks["live_offset_profiles"] = bool(
            np.all(d["peak_u"] > 0)
            and u.max() == d["peak_u"][i, j]
            and v.max() > 0
            and separation == d["offsets"][i, j]
        )
        checks["increasing_offset"] = bool(
            d["offsets"][-1].mean() > d["offsets"][0].mean()
        )
    gain, seed, a, b = np.loadtxt(out / "paired.csv", delimiter=",", skiprows=1).T
    order = np.lexsort((seed, gain))
    am, bm = a[order].reshape(15, 8), b[order].reshape(15, 8)
    by_repeat = [pearsonr(x, y).statistic for x, y in zip(am.T, bm.T)]
    measurements["paired_r_by_repeat"] = by_repeat
    checks["paired_trend"] = bool(
        np.median(by_repeat) > 0 and report["sweep_replay"]["r"] > 0
    )
    seeds = activity_results(out)
    checks["step_spike_direction"] = bool(
        len(seeds) == 5
        and all(row["trials"] == 30 for row in seeds)
        and np.median([row["r"] for row in seeds]) < 0
    )
    checks["gamma_opposition"] = report["peak_separation_deg"] > 90
    with np.load(out / "states.npz") as d:
        diff = d["exponents"][0] - d["exponents"][1]
        measurements["strong_above_moderate"] = int(np.sum(diff > 0))
        checks["stronger_diffusion"] = bool(
            np.median(diff) > 0
            and report["strong_pooled_beta"] > report["moderate_pooled_beta"]
        )
    with np.load(out / "source.npz") as d:
        checks["recording_counts"] = bool(
            len(np.unique(d["animal_id"])) == 9
            and len(d["sessions"]) == len(d["sleep"]) == 53
        )
    with np.load(out / "shuffle.npz") as d:
        measurements["within_rat_permutation_p"] = float(d["p"])
    with np.load(out / "supplement-model.npz") as d:
        checks["current_adaptation"] = bool(np.all(np.diff(d["rate"][-1]) < 0))
        checks["shift_sign"] = bool(d["ratios"][0, 0] < 1 < d["ratios"][0, 50])
    payload = {"checks": checks, "measurements": measurements}
    (out / "validation.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n"
    )
    failed = [k for k, v in checks.items() if not v]
    if failed:
        raise ValueError(f"Regression checks failed {failed}")
    print(f"{len(checks)} checks passed")
