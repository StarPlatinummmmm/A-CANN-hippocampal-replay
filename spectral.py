"""Fig. 3. Fourier perturbations and sampling on a pair of periodic axes."""

import numpy as np


def spectrum(offset):
    """Eigenvalue ratios of a Gaussian transition kernel with shifted inhibition."""
    n = 100
    k = np.arange(n)
    distance = np.minimum(k, n - k)
    kernel = np.exp(-(distance**2) / (2 * 5))
    base = np.fft.fft(kernel / kernel.sum())
    dominant = np.argsort(-abs(base))[1:21]  # exclude the uniform mode
    perturbed = base - 0.2 * np.exp(-2j * np.pi * k * offset / n)
    return abs(perturbed[dominant] / base[dominant])


def sample_paths(kind, seed=0):
    """Sample the two illustrative generators in the authors' Fig. 3 notebook.

    The ten nonzero real FFT bins correspond to twenty conjugate modes.
    Their multipliers approximate the two trends in the analytical spectrum.
    """
    n = 500
    k = np.arange(n)
    d = np.minimum(k, n - k) * 2 * np.pi / n
    weights = 512 / n * np.exp(-0.5 * (d / 0.4) ** 2) / (0.4 * np.sqrt(2 * np.pi))
    kernel = np.fft.rfft(weights)
    if kind == "quadratic":
        kernel[1:11] *= 0.9 + 0.3 * (np.arange(10) / 10) ** 2
    elif kind == "alternating":
        kernel[1:11] *= np.tile([1.5, 0.5], 5)
    else:
        raise ValueError(kind)

    # Fifty independent paths, each with two independent coordinates.
    rng = np.random.default_rng(seed)
    power = np.exp(-(((k - n // 2) / 3) ** 2))
    rates = power / (1 + 0.1 * power.sum())
    paths = []
    for i in range(200):
        noisy = rates + rng.normal(0, 0.1, (50, 2, n))
        drive = np.fft.irfft(np.fft.rfft(noisy) * kernel, n=n)
        rates = drive**2 / (1 + 0.1 * np.sum(drive**2, axis=-1, keepdims=True))
        if i % 4 == 0:
            paths.append(rates.argmax(axis=-1))
    return np.stack(paths, axis=1)
