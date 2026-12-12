# Reproducing the figures

Follow the [setup instructions](README.md#run-the-simulations) in a fresh environment. To match the direct package versions used for the examples, install `requirements-lock.txt` in place of `requirements.txt`. JAX compiles the simulation kernels on the first run. Set `JAX_PLATFORMS=cpu` to select CPU execution.

Each experiment writes to `results/` and reads its inputs from [reference](reference/README.md). The example figures and [summary tables](validation/README.md) are outputs. They are never inputs to a simulation.

- `python reproduce.py source` verifies the workbook checksum, extracts numeric tables into `source.npz` and recomputes `source.json`.
- `python reproduce.py check` runs the unit and protocol tests, including the two phase-map slices and their error bars.
- `python reproduce.py all` runs the protocols in [figure order](COVERAGE.md), draws the panels and checks the results.
- `python reproduce.py figures` redraws completed runs, repeats the supplementary analyses and refreshes the summary tables.
- `python reproduce.py validate` reruns the [qualitative checks](validate.py) on completed outputs. A failed check gives a nonzero exit code.
- `python movies.py` builds `results/replay.gif` after the ring experiment.

## Full phase grid

The bundled `reference/refit.npz` contains individual stable-law fits from a CPU run. The full calculation uses [PyLevy](https://github.com/josemiotto/pylevy) at the commit and checksum in [requirements-phase.txt](requirements-phase.txt). Install it after the main dependencies in the same environment.

```sh
python -m pip install "setuptools<82" wheel
python -m pip install --no-build-isolation --no-deps -r requirements-phase.txt
python reproduce.py phase --recompute --workers 4
```

This generates 210 arrays in `results/grid/`, each with 11 paths. Reduce the worker count to limit memory use. To repeat only the fits from these arrays, run `python reproduce.py phase --fit-only --workers 4`. Both commands save `results/refit.npz`, which takes precedence over the bundled fits on subsequent phase runs. The author archive is an independent comparison.

The main plate uses increasing physical axes for the map and both slices. The [companion plate](examples/figures/figure3-protocols.pdf) follows the published plotting notebook, which uses the stored descending axes, omits the first μ column and plots against increasing labels. Its two slices correspond to `physical[11, 9::-1]` and `physical[::-1, 6]` in the full array. The tests compare their means and population standard deviations with the workbook. The dashed curves on this plate use the notebook’s nominal γ = 1 or μ = 0.25 and stop at an exponent of 2.

## Interpreting the readouts

For Fig. 4 the scatter includes all 120 independent runs. Each of eight repeat indices also yields a correlation across the 15 gains. The simulated sweep amplitude is measured in radians, the workbook model values retain their native units and CA1 distances are in centimetres.

For Fig. 5 the main scatter uses seed 123. All five batches appear in the [seed table](validation/activity-seeds.csv). A step shares neural activity with nearby samples, so the pooled Pearson p-values are descriptive. The secondary analysis uses the preceding 20 ms mean firing rate with an independent Poisson draw. The polar arrows report circular means weighted by the original rates or distances. The peak separation uses the maxima of the two binned curves.

For Fig. 6 each condition has ten paths with matched seeds. The slope fitted to pooled mean displacements and the mean of the ten path slopes are recorded separately. Paired recording comparisons use two-sided Wilcoxon signed-rank tests within animals (Fig. 4f) or sessions (Fig. 6e). The within-animal permutation test uses the upper tail and includes the observed pairing in the denominator and numerator.
