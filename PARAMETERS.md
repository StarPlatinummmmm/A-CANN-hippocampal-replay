# Model and readouts

[Network implementation](network.py) · [Simulation protocols](protocols.py) · [Spectral sampling](spectral.py)

## Place-cell network

The integration step is 0.1 ms. Both networks represent preferred coordinates on [−π, π) and use Gaussian recurrent excitation with global divisive normalisation. The firing rate is the squared potential divided by one plus the population sum of squared potentials times k. A circular population vector decodes each coordinate.

| Quantity | Ring | Torus |
| --- | --- | --- |
| CANNs class | CANN1D_SFA | CANN2D_SFA |
| Sites | 128 | 100 × 100 |
| Gaussian width a | 0.4 rad | 0.2 rad |
| Recurrent strength J₀ | 4 | 4 |
| Normalisation k | 20 | 0.1 |
| Time constants τ and τᵥ | 1 and 48 ms, or 3 and 144 ms for the speed curve | 1 and 1 ms (Fig. 3) or 1 and 20 ms (Fig. 6) |
| Adaptation m | gain / 48 | (1 − μ) / τᵥ |

The ring rescales J₀ and k from 512 to 128 sites. The CANNs step computes recurrent excitation, membrane dynamics and adaptation decay. The ring adds the adaptation drive from the incoming potential, rectifies the updated potential and decodes the updated rates. The torus updates adaptation from the new potential and decodes the rates entering that step. A single two-dimensional kernel gives the periodic recurrent input by FFT.

Independent Gaussian increments have scales σᵤ√(dt/τ) for the potential and σₘU√(dt/τᵥ) for adaptation. Cue noise enters as an external current. The ring uses NumPy random generators and the torus uses BrainPy.

## Protocols

- **Fig. 2.** A fixed or translating cue of amplitude 0.19 drives the ring at gain 1. The moving cue travels at 0.5a/τᵥ with position jitter of 0.5 rad and current noise of 0.01. For intrinsic speed, a 500 ms cue precedes 15 s of autonomous motion at 26 gains from 0 to 2.5. The speed estimate uses signed circular increments after 8 s. The three replay examples use a 50 ms cue, current noise of 0.02 and gains 0, 1.5 and 3.5 with seed 123.
- **Fig. 3.** A 100-state Gaussian transition kernel of variance 5 receives an inhibitory shift of strength 0.2 at offsets 5 and 50. Eigenvalue magnitudes are divided by their unperturbed values. For the trajectory examples, the author notebook approximates these spectra by quadratic or alternating multipliers on the first ten Fourier pairs of a 500-site ring. Each condition uses 50 paths with two independent coordinates, 200 steps, input noise of 0.1 and seed 0.
- **Fig. 4.** Each of 15 gains from 2 to 4 has eight runs with seeds 2026–2145. Both protocols use σᵤ = σₘ = 0.01 and cue noise of 0.001. A cue of amplitude 0.005 moves at 0.55a / 144 rad/ms. From 1.9π to 2.5π of travel, a 20 ms Gaussian filter smooths the signed offset between the decoded position and cue. Sweep amplitude is the mean positive peak minus the mean negative trough. The replay fit uses the full 50 ms cue and 2 s release trace, taking non-overlapping steps at lags of 1–19 samples. We wrap each signed displacement before taking its magnitude so crossing the seam gives a positive distance.
- **Fig. 5.** Gain is 1.2, σᵤ = 0.02 and σₘ = 0.3. The spike analysis samples every 20 ms after cue removal for 30 runs of 5 s per seed (123–127). Poisson means are 1000 times the instantaneous rates. We take the shortest circular distance between consecutive samples, convert at 100 cm per radian and retain steps below 65 cm. A separate 10 s run with seed 42 adds a spatially uniform 40 Hz sine wave of amplitude 0.05. Rate and circular step size are sampled at 1 ms resolution and smoothed with a 5 ms Gaussian. The analytic phase is binned into 19 intervals with zero at the input maximum.
- **Fig. 6.** A 2 ms cue of amplitude 10 initiates 500 ms of replay. At γ = 2, σᵤ = 2 and σₘ = 2√π m a γ, the two conditions use μ = 0 and 0.5 with seeds 111–120. For both the plotted paths and the displacement estimates, we unwrap each coordinate in time before averaging 49 consecutive blocks of 100 samples (10 ms each). Displacements between block means use the shortest periodic distance. The log–log slope β relates mean displacement to lag across 10–190 ms. The plot pools trajectories before fitting. The JSON also reports the mean of the ten individual slopes.

## Phase diagram and controls

[phase_grid.py](phase_grid.py) varies μ from 0 to 1 in steps of 0.1 and γ from 0 to 1.5 in steps of 0.075. The seed is 20261206 + 231t + 11i + j for trial t, γ row i and μ column j, all indexed from zero. The [phase-map implementation](https://github.com/ZilongJi/AdaptiveAttractorForSequences/blob/e5088a82/TwoD_fun.py) uses τᵥ = 1, σᵤ = 0.5 and σₘ = 2√π m a γ. Each path contains 1,200 updates with a 20-step cue. The integration step is 0.1. The original runner uses a separate clock increment of 0.01 to count updates.

After discarding the first 199 increments, the fit uses 1,000 squared Euclidean increments of the decoded coordinates, multiplied by 10⁷ and reflected about zero. PyLevy estimates the stable index with skew and location fixed at zero and scale fixed at 2.3. The colour scale reports the trial mean of 1 + (2 − α_fit) / 1.5. The error bars show the population standard deviation across ten trials. The three examples use trial zero at (μ, γ) = (0.1, 0.975), (0.6, 0.75) and (0.8, 0). Their unwrapped positions start at sample 200 and use equal spatial scales within each panel.

The U–V control measures circular peak separation 200 ms after cue removal for seeds 123–130. The first 13 positive gains on the 20-point grid from 0 to 10 span m = 0.0110–0.1425. All eight runs sustain a localised bump throughout this range. At higher gains, residual current noise produces positive peaks even after the bump decays.

Panel d uses the middle gain and the seed closest to its median separation, with ties resolved in ascending seed order. The two profiles share a cell axis and each is normalised to its own maximum. Panel e reports the mean and population standard deviation of the eight circular offsets at each gain.

## Supplementary protocols

The isolated cell starts at U = 1, V = 0 under unit drive. Euler integration uses τ = 1 ms, τᵥ = 48 ms and gains 0.5 through 3 in steps of 0.5. The plotted rate is U² relative to its initial value. The spectral controls shift a single inhibitory diagonal of strength 0.2 on a 100-site ring. The lazy walk assigns probability 0.5 to staying at the current site and 0.25 to each neighbour. The dotted lines at offsets 25 and 75 mark quarter periods of the first mode.

The session shuffle uses seed 2026 and 1,000 permutations of the replay exponents within each rat. Session counts and sweep amplitudes stay fixed.
