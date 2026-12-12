# Reproducing the figures

Run `python reproduce.py check` for the network, periodic geometry, statistical and spectral tests. Run `python reproduce.py all` to regenerate the simulations and figures. Both commands work from a clean checkout with the [dependencies](requirements.txt) installed. The first run includes JAX compilation.

## Reading the results

The generated `simulation.json` contains model estimates, while `source.json` contains statistics from the [published tables](reference/README.md). The values below come from the fixed-seed CPU run. The model aims to recover the direction and structure of the effects.

| Paper | Simulation or analysis | Result |
| --- | --- | --- |
| Fig. 2b–f | Stationary and moving cues, intrinsic motion and three release trials | Drift emerges near m = 1/48. The maximum absolute difference across the 26 published speed values is 0.0624 rad/s or less. |
| Fig. 3a–b, d–h | Author phase grid and offset data, recalculated spectral ratios and simulated sampling paths | Alternating scaling spreads samples over a wider area than quadratic scaling. |
| Fig. 4a–b | Matched adaptation across navigation and replay | Pearson r = 0.859 for 120 pairs. The workbook gives r = 0.774 for the published model. |
| Fig. 4e–f | Published CA1 data | Across 53 sessions, r = 0.499. Across nine animals, mean replay exponents are 0.750 and 0.776 for short and long sequences. |
| Fig. 5a–e | Simulation and published binned spike counts | The simulated step–spike association is weak (r = −0.023, nominal p = 0.052, 7,070 steps). The rate and step peaks are 151.6° apart. |
| Fig. 6a, e | Two-dimensional movement and paired CA1 data | Pooled model slopes are 0.887 and 0.747 for strong and moderate adaptation. Mean recorded exponents are 0.764 awake and 0.687 asleep. |

## Scope and interpretation

- The phase map averages 10 archived fits per parameter pair after restoring both axes to increasing order. The two curves use the workbook’s Fig. 3b coordinates directly. The map uses the archive’s transformed index. The curves report the published exponent α. No stable-distribution refitting is required.
- The Fourier calculation uses shifted inhibition at offsets 5 and 50. The trajectory illustrations follow the author notebook’s separate sampling experiment with approximate spectral multipliers. See [parameters](PARAMETERS.md).
- The model scatter in Fig. 4 retains the workbook values in native units. The new runs use radians, and the CA1 scatter uses centimetres. Pearson correlations are invariant to a constant positive scale factor.
- Fig. 5 uses the released simulation protocol at one gain. Its negative correlation falls short of the 0.05 threshold in this run. The nominal Pearson test pools repeated time samples. The experimental panel shows means and standard errors across sessions. The workbook contains six binned values per session, insufficient to recover an event-level correlation.
- Paired tests use two-sided Wilcoxon signed ranks. Fig. 4f pairs conditions within animals and Fig. 6e pairs states within sessions. The two-dimensional simulations report both the slope of the pooled displacement curve and the average of the slopes fitted to individual paths.
- The repository covers the analyses listed above. Conceptual drawings, supplementary figures and the raw recording pipeline are outside this set.

## Files

Each figure reads its own compressed NumPy file and the extracted source tables. The paired protocol also saves `paired.csv` with gain, seed, sweep amplitude and replay exponent for every run. To update a single figure, rerun its [command](README.md). After all protocols have completed, `python reproduce.py figures` also refreshes the combined model summary.

The local panel letters follow the reading order of each layout. The figure numbers refer to the final journal article. The activity and slow-gamma notebooks in the author release carry the working number 7 and correspond to published Fig. 5.
