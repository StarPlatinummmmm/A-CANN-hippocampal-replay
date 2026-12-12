"""Model controls and session-level analyses for the supplementary figures."""

import numpy as np
from scipy.stats import pearsonr

from plates import INK, ORANGE, TEAL, layout, plt
from spectral import spectrum


def current_step():
    """Isolated cell under constant drive, in the units of the ring model."""
    dt = 0.1
    times = np.arange(0, 100, dt)
    strengths = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    u = np.ones_like(strengths)
    v = np.zeros_like(u)
    rates = []
    for _ in times:
        rates.append(u**2)
        u, v = u + dt * (-u + 1 - v), v + dt * (-v + strengths * u) / 48
    return times, strengths, np.stack(rates)


def perturbations():
    """Shifted inhibitory diagonals on the Gaussian and lazy random walks."""
    n = 100
    k = np.arange(n)
    gaussian = np.exp(-(np.minimum(k, n - k) ** 2) / 10)
    base = np.fft.fft(gaussian / gaussian.sum()).real
    shifted = base[None, :] - 0.2 * np.exp(-2j * np.pi * np.outer([2, 15], k) / n)
    lazy = 0.5 + 0.5 * np.cos(2 * np.pi * k / n)
    # Eq. 46 gives the additive Fourier perturbation for every shift.
    ratios = (
        np.abs(lazy[1:21, None] - 0.2 * np.exp(-2j * np.pi * np.outer(k[1:21], k) / n))
        / lazy[1:21, None]
    )
    return base, shifted, ratios


def shuffle_by_animal(sessions, ids, seed=2026):
    """Randomise day labels within animals and keep group sizes unchanged."""
    rng = np.random.default_rng(seed)
    x, y = sessions.T
    shuffled = np.empty((1000, len(y)))
    for animal in np.unique(ids):
        mask = ids == animal
        shuffled[:, mask] = rng.permuted(np.tile(y[mask], (1000, 1)), axis=1)
    return pearsonr(np.broadcast_to(x, shuffled.shape), shuffled, axis=1).statistic


def simulations(out):
    fig, axes = layout(2, 3, "abcdef")
    time, m, rates = current_step()
    cell = axes[0, 0]
    for strength, rate in zip(m, rates.T):
        cell.plot(time, rate, color=plt.cm.viridis((3 - strength) / 3))
    cell.set(
        title="S1a · Constant drive", xlabel="Time (ms)", ylabel="Rate / initial rate"
    )
    cell.text(
        0.96,
        0.93,
        "Stronger adaptation ↓",
        va="top",
        ha="right",
        transform=cell.transAxes,
    )
    base, shifted, ratios = perturbations()
    for ax, y, off in zip(axes[0, 1:], shifted, [2, 15]):
        ax.plot(
            np.stack([base, y.real]),
            np.stack([np.zeros_like(base), y.imag]),
            color="#cfdae0",
            lw=0.5,
        )
        ax.scatter(y.real, y.imag, c=np.arange(100), s=5, cmap="viridis")
        ax.set(title=f"S3a · Shift {off}", xlabel="Real part", ylabel="Imaginary part")
    gauss, main, grid = axes[1]
    for shift, c in zip([5, 15, 50], [ORANGE, "#82736a", TEAL]):
        gauss.plot(np.arange(1, 21), spectrum(shift), "o-", color=c, label=str(shift))
    gauss.set(
        title="S3b · Gaussian walk",
        xlabel="Mode rank",
        ylabel="Eigenvalue ratio",
        ylim=(0.38, 1.95),
    )
    gauss.legend(handlelength=0.8, ncol=3, columnspacing=0.7, loc="upper center")
    main.plot(ratios[0] - 1, color=TEAL)
    main.axhline(0, color=INK, lw=0.7)
    main.set(
        title="S3d · First nonconstant mode",
        xlabel="Shift (sites)",
        ylabel="Magnitude ratio − 1",
    )
    img = grid.imshow(
        ratios - 1,
        cmap="RdBu_r",
        aspect="auto",
        origin="lower",
        extent=(-0.5, 99.5, 0.5, 20.5),
        vmin=-0.31,
        vmax=0.31,
    )
    for ax in (main, grid):
        for j in (25, 75):
            ax.axvline(j, ls=":", color=INK, lw=0.8)
    grid.set(
        title="S3e · Lazy walk",
        xlabel="Shift (sites)",
        ylabel="Mode",
        yticks=[1, 5, 10, 15, 20],
    )
    pos = grid.get_position()
    grid.set_position([pos.x0, pos.y0, pos.width * 0.83, pos.height])
    fig.colorbar(img, cax=grid.inset_axes([1.04, 0, 0.05, 1]), ticks=[-0.3, 0, 0.3])
    np.savez_compressed(
        out / "supplement-model.npz",
        time=time,
        strength=m,
        rate=rates,
        ratios=ratios,
        base=base,
        shifted=shifted,
    )
    save(fig, out / "supplement-model.pdf")


def recordings(out):
    with np.load(out / "source.npz") as data:
        ids = data["animal_id"]
        sessions = data["sessions"]
        sleep = data["sleep"][:, 1]
    fig, axes = layout(3, 3, "abcdefghi")
    for ax, animal in zip(axes.flat, np.unique(ids), strict=True):
        x, y = sessions[ids == animal].T
        ax.scatter(x, y, color=TEAL, s=14)
        if len(x) > 2:
            xx = np.array([x.min(), x.max()])
            ax.plot(xx, np.polyval(np.polyfit(x, y, 1), xx), color=ORANGE)
        ax.set(
            title=f"{animal} · {len(x)} sessions",
            xlabel="Sweep span (cm)",
            ylabel="Replay exponent",
            xlim=(27, 66),
            ylim=(0.55, 1.1),
        )
    save(fig, out / "supplement-S5.pdf")
    shuffled = shuffle_by_animal(sessions, ids)
    observed = pearsonr(*sessions.T).statistic
    p = (1 + np.sum(shuffled >= observed)) / (1 + len(shuffled))
    fig, axes = layout(1, 2, "ab")
    perm, hist = axes[0]
    perm.hist(shuffled, bins=32, color=TEAL, alpha=0.85)
    perm.axvline(observed, color=ORANGE, label="Observed")
    perm.axvline(
        np.percentile(shuffled, 95), ls="--", color=INK, label="95th percentile"
    )
    perm.set(
        title=f"S6b · Within-animal shuffle (p = {p:.3f})",
        xlabel="Pearson r",
        ylabel="Shuffles",
    )
    perm.legend(loc="upper left", handlelength=1)
    hist.hist(sleep, bins=12, color=TEAL, alpha=0.85)
    hist.axvline(0.5, ls="--", color=INK, label="Brownian")
    hist.axvline(np.percentile(sleep, 5), color=ORANGE, label="5th percentile")
    hist.set(
        title="S10c · Sleep replay", xlabel="Diffusion exponent", ylabel="Sessions"
    )
    hist.legend(loc="upper right", handlelength=1)
    save(fig, out / "supplement-sessions.pdf")
    np.savez_compressed(out / "shuffle.npz", r=shuffled, observed=observed, p=p)


def save(fig, path):
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(path)
