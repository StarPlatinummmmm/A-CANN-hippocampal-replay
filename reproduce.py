"""Run a single replay protocol or regenerate all five figure sets."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from metrics import summarize
from source import phase, published

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def main():
    os.chdir(ROOT)
    from plates import PLOTS, render

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["all", *PLOTS, "source", "figures", "check"])
    task = parser.parse_args().task
    if task == "check":
        return subprocess.call([sys.executable, "-m", "pytest", "-q"])
    OUT.mkdir(exist_ok=True)
    published(OUT)
    if task == "source":
        return 0
    jobs = list(PLOTS) if task in ("all", "figures") else [task]
    for key in jobs:
        if task == "figures":
            if not (OUT / f"{key}.npz").exists():
                parser.error(
                    f"Missing {key} results. Run python reproduce.py {key} first."
                )
        elif key == "phase":
            phase(OUT)
        else:
            import brainpy.math as bm

            import protocols

            bm.set_dt(protocols.DT)
            jobs_by_name = {
                "ring": protocols.ring,
                "paired": protocols.paired,
                "activity": protocols.activity,
                "states": protocols.states,
            }
            jobs_by_name[key]()
        render(key)
    if task in ("all", "figures"):
        summarize(OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
