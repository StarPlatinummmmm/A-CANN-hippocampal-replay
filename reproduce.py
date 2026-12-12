"""Reproduce hippocampal replay experiments from the repository root."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def missing_figure_inputs(out, jobs):
    """Check every simulation output before redrawing the first panel."""
    companions = {
        "phase": ("regimes.npz", "offsets.npz"),
        "paired": ("paired.csv",),
        "activity": ("activity-seeds.csv",),
    }
    for job in jobs:
        required = (f"{job}.npz", *companions.get(job, ()))
        missing = [name for name in required if not (out / name).is_file()]
        if missing:
            yield f"{', '.join(missing)} — run python reproduce.py {job}"


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task",
        choices=(
            "check",
            "source",
            "ring",
            "phase",
            "paired",
            "activity",
            "states",
            "supplements",
            "all",
            "figures",
            "validate",
        ),
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--recompute",
        action="store_true",
        help="Simulate 2,310 trajectories and refit the phase map.",
    )
    modes.add_argument(
        "--fit-only",
        action="store_true",
        help="Refit trajectories saved by --recompute.",
    )
    parser.add_argument(
        "--workers", type=int, default=2, help="Parallel workers for the phase grid."
    )
    args = parser.parse_args()
    task = args.task
    if (args.recompute or args.fit_only) and task not in ("all", "phase"):
        parser.error("Use phase or all to refit the grid.")
    if args.workers < 1:
        parser.error("At least one worker is required.")
    if task == "check":
        return subprocess.call([sys.executable, "-m", "pytest", "-q"])
    from validate import activity_results, evaluate

    if task == "validate":
        evaluate(OUT)
        return 0

    from source import phase, published

    OUT.mkdir(exist_ok=True)
    published(OUT)
    if task == "source":
        return 0

    from plates import PLOTS, render

    if task in ("all", "figures"):
        jobs = list(PLOTS)
    else:
        jobs = [] if task == "supplements" else [task]
    if jobs and task != "figures":
        import brainpy.math as bm

        import protocols

        bm.set_dt(protocols.DT)
        run = {
            "ring": protocols.ring,
            "paired": protocols.paired,
            "activity": protocols.activity,
            "states": protocols.states,
        }
    if task == "figures":
        missing = list(missing_figure_inputs(OUT, jobs))
        if missing:
            parser.error("Missing figure inputs in results/\n" + "\n".join(missing))
    for key in jobs:
        if task != "figures" and key == "phase":
            from phase_grid import recompute

            if args.recompute or args.fit_only:
                recompute(OUT, args.workers, args.fit_only)
            path = OUT / "refit.npz"
            phase(OUT, path if path.is_file() else None)
            protocols.offsets()
            protocols.regimes()
        elif task != "figures":
            run[key]()
        if key == "activity":
            activity_results(OUT)
        render(key)
    if task in ("all", "figures", "supplements"):
        from supplements import recordings, simulations

        simulations(OUT)
        recordings(OUT)
    if task in ("all", "figures"):
        evaluate(OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
