# Dynamical modulation of hippocampal replay through firing rate adaptation

[![Nature Communications 2026](https://img.shields.io/badge/Nature%20Communications-2026-blue)](https://doi.org/10.1038/s41467-025-68042-3)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)
[![Original Code](https://img.shields.io/badge/Original%20Code-v1.0-24292f?logo=github)](https://github.com/ZilongJi/AdaptiveAttractorForSequences/tree/v1.0)

**Zilong Ji<sup>1,2,3†</sup>, Tianhao Chu<sup>1,2†</sup>, Xingsi Dong<sup>2†</sup>, Changmin Yu<sup>4</sup>, Daniel Bush<sup>5</sup>, Neil Burgess<sup>3,6&#42;</sup>, and Si Wu<sup>1,2,7,8&#42;</sup>**

<sup>1</sup> School of Psychological and Cognitive Sciences, Peking University, Beijing, China<br>
<sup>2</sup> Peking-Tsinghua Center for Life Sciences, Academy for Advanced Interdisciplinary Studies, Peking University, Beijing, China<br>
<sup>3</sup> Institute of Cognitive Neuroscience, University College London, London, UK<br>
<sup>4</sup> Computational and Biological Learning Lab, Department of Engineering, University of Cambridge, Cambridge, UK<br>
<sup>5</sup> Department of Neuroscience, Physiology and Pharmacology, University College London, London, UK<br>
<sup>6</sup> UCL Queen Square Institute of Neurology, University College London, London, UK<br>
<sup>7</sup> PKU-IDG/McGovern Institute for Brain Research, Peking University, Beijing, China<br>
<sup>8</sup> Center of Quantitative Biology, Peking University, Beijing, China

<sub>† Equal contribution · * Corresponding authors · Neil Burgess ([n.burgess@ucl.ac.uk](mailto:n.burgess@ucl.ac.uk)) · Si Wu ([siwu@pku.edu.cn](mailto:siwu@pku.edu.cn))</sub>

---

![Three simulations with increasing adaptation, showing the instantaneous rate profile above its history during 200 ms of replay](examples/replay.gif)

The white line marks the instant shown above each raster. All three networks receive the same cue and noise realisation. The animation plays 200 ms of simulated activity in about five seconds.

## Overview

After a brief position cue ends, a packet of place-cell activity continues to move through the network. Stronger firing rate adaptation increases the spread of replay during rest and the span of theta sweeps during navigation.

[Figure coverage](COVERAGE.md) · [Model parameters](PARAMETERS.md) · [Reproduction guide](REPRODUCIBILITY.md) · [Validation results](validation/README.md)

### Slow gamma sets the timing of replay steps

In this two-dimensional extension of the [Fig. 5 experiment](examples/figures/figure5.pdf), a 40 Hz input modulates population activity. The largest replay steps occur near troughs in the population firing rate.

<p align="center">
  <img src="examples/slow-gamma.gif" width="560" alt="Population firing rate, a moving activity bump on a 48 × 48 periodic sheet, and replay step size over 200 ms. Peaks in step size coincide with dips in firing rate.">
</p>

The orange path traces the decoded position of the bump. Each step measures the distance it travels in 1 ms.

## Quick start

The model uses the adaptive ring and torus in [CANNs](https://pypi.org/project/canns/). A CANNs tracking task follows a [canns-lib](https://pypi.org/project/canns-lib/) agent around a periodic track and maps its positions to the ring's input profile. The examples use Python 3.13 on CPU.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py check
python reproduce.py all
```

The default run generates the main figures, supplementary analyses and a [validation report](validation/validation.json) in `results/`. It uses the included fits for the Fig. 3 phase map and simulates the three marked trajectories. To regenerate all 2,310 trajectories and refit their step distributions, follow the [full grid instructions](REPRODUCIBILITY.md#full-phase-grid).

## Experiments

| Run independently | Preview | Question |
| --- | --- | --- |
| `python reproduce.py ring` | [Fig. 2](examples/figures/figure2.pdf) | When does activity continue to travel after cue removal? |
| `python reproduce.py phase` | [Fig. 3](examples/figures/figure3.pdf) · [Trajectories and reference curves](examples/figures/figure3-protocols.pdf) | How do adaptation and noise shape replay? |
| `python reproduce.py paired` | [Fig. 4](examples/figures/figure4.pdf) | Do larger theta sweeps predict faster spreading during replay? |
| `python reproduce.py activity` | [Fig. 5](examples/figures/figure5.pdf) · [Controls](examples/figures/figure5-controls.pdf) | How do replay steps relate to spike counts and slow gamma phase? |
| `python reproduce.py states` | [Fig. 6](examples/figures/figure6.pdf) | How does diffusion change with adaptation? |
| `python reproduce.py supplements` | [Cell and spectral analyses](examples/figures/supplement-model.pdf) · [Animals](examples/figures/supplement-S5.pdf) · [Sessions](examples/figures/supplement-sessions.pdf) | How do the mechanisms and session-level results hold up across conditions? |

Experimental comparisons use the journal’s [Source Data](reference/README.md). Run `python reproduce.py validate` to check the completed simulations or `python movies.py` to recreate the animation from Fig. 2.

## Citation

```bibtex
@article{Ji2026Replay,
  author  = {Ji, Zilong and Chu, Tianhao and Dong, Xingsi and Yu, Changmin and Bush, Daniel and Burgess, Neil and Wu, Si},
  title   = {Dynamical modulation of hippocampal replay through firing rate adaptation},
  journal = {Nature Communications},
  year    = {2026},
  volume  = {17},
  pages   = {1282},
  doi     = {10.1038/s41467-025-68042-3}
}
```

## License

The reproduction code is released under the [MIT License](LICENSE). See the [data sources](reference/README.md) for the journal workbook and original model arrays.
