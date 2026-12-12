# Reference run

These files summarise a CPU run with the [listed versions](../requirements-lock.txt). Run `python reproduce.py all` to generate a new set under `results/`. The [validation checks](../validate.py) test the direction and structure of each effect.

| Readout | Result |
| --- | --- |
| Replay after cue removal | Absolute displacement rises from 0.028 to 1.794 to 3.678 rad across the three gains. |
| Phase diagram | Across 231 conditions, r = 0.99982 with the author map and mean absolute error = 0.00452 in the displayed index. |
| Sweep span and replay exponent | Across [120 pairs](paired.csv), r = 0.859. All eight repeat-wise correlations are positive (0.809–0.912). |
| Step size and spike count | All [five batches](activity-seeds.csv) show weak negative correlations (−0.043 to −0.021). Nominal p exceeds 0.05 for seeds 123 and 124. The preceding-window control also gives a negative association in every batch. |
| Slow gamma | The binned rate and step maxima are 151.6° apart. |
| Two-dimensional diffusion | Pooled slopes are 0.887 and 0.747 for strong and moderate adaptation. Nine of ten matched seeds show the same ordering. |
| CA1 observations | Across 53 sessions, r = 0.499 between sweep span and replay exponent. The within-animal permutation test gives p = 0.012. Paired awake and sleep means are 0.764 and 0.687. |

[Model estimates](simulation.json) · [Journal tables](source.json) · [Checks and per-repeat estimates](validation.json) · [Methods](../REPRODUCIBILITY.md)
