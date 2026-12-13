# Reproducing the figures

Follow the [setup instructions](README.md#quick-start) in a fresh environment. To match the direct package versions used for the examples, install `requirements-lock.txt` in place of `requirements.txt`. JAX compiles the simulation kernels on the first run. Set `JAX_PLATFORMS=cpu` to select CPU execution.

Each experiment writes to `results/` and reads its inputs from [reference](reference/README.md). The [summary tables](validation/README.md) report the fixed-seed CPU results.

- `python reproduce.py source` verifies the workbook checksum, extracts numeric tables into `source.npz` and recomputes `source.json`.
- `python reproduce.py check` runs the unit and protocol tests, including the two phase-map slices and their error bars.
- `python reproduce.py all` runs the protocols in [figure order](COVERAGE.md), draws the panels and checks the results.
- `python reproduce.py figures` redraws completed runs, repeats the supplementary analyses and refreshes the summary tables.
- `python reproduce.py validate` reruns the [qualitative checks](validate.py) on completed outputs. A failed check gives a nonzero exit code.
- `python movies.py` builds `results/replay.gif` after the ring experiment.

## Ring trials

The [tracking task](geometry.py) starts at t = 0 and samples the cue every 0.1 ms. Fig. 4 reuses the position-dependent input profile for paired runs, drawing new noise for each trial. Fig. 2 measures drift with the same noisy input across all 26 gains. The [compiled scan](network.py) resets the ring for each gain and returns only the decoded angles for this measurement.

## Full phase grid

The bundled `reference/refit.npz` contains individual stable-law fits from a CPU run. The full calculation uses [PyLevy](https://github.com/josemiotto/pylevy) at the commit and checksum in [requirements-phase.txt](requirements-phase.txt). Install it after the main dependencies in the same environment.

```sh
python -m pip install "setuptools<82" wheel
python -m pip install --no-build-isolation --no-deps -r requirements-phase.txt
python reproduce.py phase --recompute --workers 4
```

This generates 210 arrays in `results/grid/`, each with 11 paths. Reduce the worker count to limit memory use. To repeat only the fits from these arrays, run `python reproduce.py phase --fit-only --workers 4`. Both commands save `results/refit.npz`, which takes precedence over the bundled fits on subsequent phase runs. The author archive is an independent comparison.

Fig. 3 shows the physical μ and γ coordinates and the mean U–V peak separation across eight seeds. The phase command saves the paired profiles (`u_profile` and `v_profile`), seed, gain and per-run offsets in `results/offsets.npz`. The [companion plate](examples/figures/figure3-protocols.pdf) compares the fits with the published Fig. 3b curves and shows the original offset measurements.

## Interpreting the readouts

For Fig. 4 the scatter includes all 120 independent runs. Each of eight repeat indices also yields a correlation across the 15 gains. The simulated sweep amplitude is measured in radians, the workbook model values retain their native units and CA1 distances are in centimetres.

In Fig. 5, spike count and step size correlate negatively across [all five seeds](validation/activity-seeds.csv) (r = −0.042 to −0.021). The scatter uses seed 123. The control draws Poisson counts from the mean rate over the preceding 20 ms. Polar arrows show weighted circular means, while peak separation measures the angle between the maxima of the two binned curves.

For Fig. 6 each condition has ten paths with matched seeds. The slope fitted to pooled mean displacements and the mean of the ten path slopes are recorded separately. Paired recording comparisons use two-sided Wilcoxon signed-rank tests within animals (Fig. 4f) or sessions (Fig. 6e). The within-animal permutation test uses the upper tail and includes the observed pairing in the denominator and numerator.
