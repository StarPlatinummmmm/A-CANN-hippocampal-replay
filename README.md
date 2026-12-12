# Dynamical modulation of hippocampal replay through firing rate adaptation

Zilong Ji, Tianhao Chu, Xingsi Dong, Changmin Yu, Daniel Bush, Neil Burgess and Si Wu<br>
[*Nature Communications* **17**, 1282 (2026)](https://doi.org/10.1038/s41467-025-68042-3) · [Author code](https://github.com/ZilongJi/AdaptiveAttractorForSequences/tree/v1.0) · [Source Data](reference/README.md)

After a brief position cue ends, a localised packet of place-cell activity continues to move through the network. Increasing firing rate adaptation changes how far it travels during replay and how widely it sweeps around the animal’s position during navigation.

![Three simulations with increasing adaptation, showing the instantaneous rate profile above its history during 200 ms of replay](examples/replay.gif)

The white line marks the instant shown above each raster. All three networks receive the same cue and noise realisation. The animation plays 200 ms of simulated activity in about five seconds.

## Run the simulations

The model uses the adaptive ring and torus in [CANNs](https://pypi.org/project/canns/). A [canns-lib](https://pypi.org/project/canns-lib/) agent follows the prescribed track in a periodic environment. The examples use Python 3.13 on CPU.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py check
python reproduce.py all
```

The default run generates the main figures, supplementary analyses and a [validation report](validation/validation.json) in `results/`. It uses the included fits for the Fig. 3 phase map and simulates the three marked trajectories. To regenerate all 2,310 trajectories and refit their step distributions, follow the [full grid instructions](REPRODUCIBILITY.md#full-phase-grid).

| Run independently | Preview | Question |
| --- | --- | --- |
| `python reproduce.py ring` | [Fig. 2](examples/figures/figure2.pdf) | When does activity continue to travel after cue removal? |
| `python reproduce.py phase` | [Fig. 3](examples/figures/figure3.pdf) · [Trajectories and indexing](examples/figures/figure3-protocols.pdf) | How do adaptation and noise shape replay? |
| `python reproduce.py paired` | [Fig. 4](examples/figures/figure4.pdf) | Do larger theta sweeps predict faster spreading during replay? |
| `python reproduce.py activity` | [Fig. 5](examples/figures/figure5.pdf) · [Controls](examples/figures/figure5-controls.pdf) | How do replay steps relate to spike counts and slow gamma phase? |
| `python reproduce.py states` | [Fig. 6](examples/figures/figure6.pdf) | How does diffusion change with adaptation? |
| `python reproduce.py supplements` | [Cell and spectral analyses](examples/figures/supplement-model.pdf) · [Animals](examples/figures/supplement-S5.pdf) · [Sessions](examples/figures/supplement-sessions.pdf) | How do the mechanisms and session-level results hold up across conditions? |

Experimental comparisons use the journal’s Source Data tables. The [coverage guide](COVERAGE.md) identifies the input for each panel. See [parameters](PARAMETERS.md) for model definitions and [reproduction notes](REPRODUCIBILITY.md) for seeds, statistical interpretation and additional commands.
