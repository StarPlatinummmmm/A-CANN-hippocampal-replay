# Dynamical modulation of hippocampal replay through firing rate adaptation

Zilong Ji, Tianhao Chu, Xingsi Dong, Changmin Yu, Daniel Bush, Neil Burgess and Si Wu<br>
[*Nature Communications* **17**, 1282 (2026)](https://doi.org/10.1038/s41467-025-68042-3) · [Author code](https://github.com/ZilongJi/AdaptiveAttractorForSequences/tree/v1.0) · [Source Data](reference/README.md)

After a brief position cue ends, a localised packet of place-cell activity continues to move through the network. Increasing firing rate adaptation changes how far it travels during replay and how widely it sweeps around the animal’s position during navigation.

![Three simulations with increasing adaptation, showing the instantaneous rate profile above its history during 200 ms of replay](examples/replay.gif)

The white line marks the instant shown above each raster. All three networks receive the same cue and noise realisation. The animation plays 200 ms of simulated activity in about five seconds.

## Run the simulations

The code uses the [CANNs](https://pypi.org/project/canns/) adaptive ring and toroidal networks with periodic spatial geometry from [canns-lib](https://pypi.org/project/canns-lib/). The commands below were tested with Python 3.13 on CPU.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py check
python reproduce.py all
```

Each experiment also runs independently. All outputs go to `results/`. Each numbered figure is saved as a PDF and PNG. The compact panels have their own lettering.

| Command | Output | Analysis |
| --- | --- | --- |
| `python reproduce.py ring` | Fig. 2 | Place fields, intrinsic speed and replay after cue removal |
| `python reproduce.py phase` | Fig. 3 | Archived phase diagram, adaptation offset, Fourier spectra and simulated trajectories |
| `python reproduce.py paired` | Fig. 4 | 120 paired simulations alongside published model and CA1 data |
| `python reproduce.py activity` | Fig. 5 | Spike counts, replay displacement and phase locking to 40 Hz input |
| `python reproduce.py states` | Fig. 6 | Two-dimensional diffusion and paired awake and sleep recordings |
| `python reproduce.py source` | `source.json`, `source.npz` | Statistics and tables from the journal workbook |
| `python reproduce.py figures` | Figs. 2–6 | Redraw all figures from completed runs |
| `python movies.py` | `replay.gif` | Animate the output of `ring` |

The [protocols](protocols.py) specify the stimuli, random seeds and readouts. See [model parameters](PARAMETERS.md) and [reproduction notes](REPRODUCIBILITY.md) for the distinction between simulation results, archived model outputs and experimental summaries.
