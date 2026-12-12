"""A4-width figure panels for the replay experiments."""

from pathlib import Path

import matplotlib

from geometry import field_blocks
from metrics import pooled

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr

TEAL, ORANGE, INK = "#027f96", "#cd600d", "#203445"
OUT = Path("results")
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.titleweight": "bold",
        "axes.titlepad": 7,
        "axes.labelsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.frameon": False,
        "lines.linewidth": 1.2,
        "lines.markersize": 3,
        "pdf.fonttype": 42,
    }
)


def layout(rows, cols, letters):
    height = rows * 65
    fig, axes = plt.subplots(
        rows, cols, squeeze=False, figsize=(210 / 25.4, height / 25.4)
    )
    fig.subplots_adjust(
        left=0.085,
        right=0.976,
        bottom=14 / height,
        top=1 - 13 / height,
        hspace=27 / 38,
        wspace=0.55 if cols == 4 else 0.42,
    )
    for ax, letter in zip(axes.flat, letters, strict=True):
        pos = ax.get_position()
        fig.text(pos.x0 - 15 / 210, pos.y1 + 6 / height, letter, weight="bold", size=11)
    return fig, axes


def heat(ax, rates, duration, title, unit="ms"):
    ax.imshow(
        rates.T,
        extent=[0, duration, 0, 128],
        aspect="auto",
        origin="lower",
        cmap="inferno",
        vmin=0,
        vmax=0.0033,
        interpolation="nearest",
    )
    ax.set(
        title=title, xlabel=f"Time ({unit})", ylabel="Cell index", yticks=[0, 64, 128]
    )


def ring(d, s):
    fig, axes = layout(2, 3, "abcdef")
    bump, fields, drift = axes[0]
    bump.plot(d["fixed"] * 1000, color=TEAL)
    bump.fill_between(np.arange(128), d["fixed"] * 1000, color=TEAL, alpha=0.12)
    bump.set(
        title="Stationary input",
        xlabel="Cell index",
        ylabel="Rate (a.u. × 10³)",
        xlim=(0, 128),
    )
    heat(fields, d["fields"], 2 * np.pi, "Moving input")
    fields.set_xlabel("Distance on ring (rad)")
    drift.plot(*s["speed"].T, color=ORANGE, label="Source Data")
    drift.plot(d["gains"] / 48, d["speeds"], "o", color=TEAL, label="CANNs")
    drift.axvline(1 / 48, color=INK, lw=0.8, ls=":", ymax=0.6)
    drift.set(
        title="Intrinsic speed", xlabel="Adaptation strength m", ylabel="Speed (rad/s)"
    )
    drift.legend(loc="upper left", handlelength=1.2)
    for ax, rates, g in zip(axes[1], d["rates"], [0, 1.5, 3.5]):
        heat(ax, rates, 200, f"Replay at m = {g / 48:.3f}")
    return fig


def phase(d, s):
    fig, axes = layout(3, 3, "abcdefghi")
    grid, mu, gamma = axes[0]
    img = grid.pcolormesh(
        d["mu"],
        d["gamma"],
        d["index"],
        shading="nearest",
        cmap="viridis",
        vmin=1,
        vmax=2,
    )
    grid.set(
        title="Refitted phase diagram",
        xlabel="Distance to threshold μ",
        ylabel="Noise γ",
    )
    pos = grid.get_position()
    grid.set_position([pos.x0, pos.y0, pos.width * 0.85, pos.height])
    grid.set_xticks([0, 0.5, 1])
    with np.load(OUT / "regimes.npz") as examples:
        grid.scatter(
            *examples["coordinates"].T,
            s=19,
            c=[ORANGE, TEAL, INK],
            edgecolors="white",
            linewidths=0.5,
            zorder=3,
        )
    fig.colorbar(img, cax=grid.inset_axes([1.035, 0, 0.05, 1]), ticks=[1, 1.5, 2])
    grid.axhline(d["gamma"][11], lw=0.8, ls="--", color="white")
    grid.axvline(d["mu"][6], lw=0.8, ls="--", color="white")
    for ax, x, idx, title, label in [
        (mu, d["mu"], (11, slice(None)), "Noise γ = 0.825", "Distance to threshold μ"),
        (gamma, d["gamma"], (slice(None), 6), "Distance μ = 0.6", "Noise γ"),
    ]:
        ax.plot(x, d["archive"][idx], lw=1.5, color=ORANGE, label="Archive")
        ax.errorbar(
            x,
            d["index"][idx],
            yerr=d["spread"][idx],
            fmt="o",
            color=TEAL,
            capsize=2,
            label="Refit",
        )
        ax.set(xlabel=label, ylabel="Transformed index", title=title, ylim=(0.9, 2.1))
        ax.legend(loc="lower left" if ax is mu else "lower right", handlelength=1)
    uv, offset, spec = axes[1]
    with np.load(OUT / "offsets.npz") as off:
        for key, color, label in [
            ("u_profile", TEAL, "Drive U"),
            ("v_profile", ORANGE, "Adaptation V"),
        ]:
            profile = off[key]
            uv.plot(profile / profile.max(), color=color, label=label)
        uv.set(
            title="Delayed adaptation", xlabel="Cell index", ylabel="Fraction of peak"
        )
        uv.legend(loc="upper left", handlelength=1)
        offset.errorbar(
            off["adaptation"],
            off["offsets"].mean(axis=1),
            yerr=off["offsets"].std(axis=1),
            fmt="o-",
            color=TEAL,
            capsize=2,
            label="CANNs · 8 seeds",
        )
    offset.set(
        title="U–V offset after release",
        xlabel="Adaptation strength m",
        ylabel="Peak offset (sites)",
    )
    offset.set_ylim(bottom=0, top=offset.get_ylim()[1] * 1.2)
    offset.legend(loc="upper left", handlelength=1)
    spec.axhline(1, ls=":", color=INK)
    for key, c, l in [("weak", ORANGE, "s = 5"), ("strong", TEAL, "s = 50")]:
        spec.plot(np.arange(1, 21), d[key], "o-", color=c, label=l)
    spec.set(
        title="Fourier spectrum",
        xlabel="Mode rank",
        ylabel="Eigenvalue ratio",
        ylim=(0.38, 1.88),
    )
    spec.legend(loc="upper center", ncol=2, handlelength=1)
    modes, local, far = axes[2]
    theta = np.linspace(0, 2 * np.pi, 200)
    for k in range(1, 6):
        modes.plot(theta, k + 0.38 * np.cos(k * theta), color=TEAL)
    modes.set(
        title="Fourier modes",
        xticks=[0, np.pi, 2 * np.pi],
        xticklabels=["0", "π", "2π"],
        yticks=range(1, 6),
        xlabel="Position (rad)",
        ylabel="Frequency index",
    )
    for ax, key, label, color in [
        (local, "quadratic", "Quadratic scaling", ORANGE),
        (far, "alternating", "Alternating scaling", TEAL),
    ]:
        paths = d[key]
        # Do not connect jumps across a periodic boundary.
        for path in paths:
            boundaries = (
                np.flatnonzero((np.abs(np.diff(path, axis=0)) > 250).any(axis=1)) + 1
            )
            for piece in np.split(path, boundaries):
                ax.plot(
                    *piece.T,
                    color=color,
                    alpha=0.45,
                    lw=0.55,
                    marker=".",
                    markersize=1.1,
                )
        ax.set(
            xlim=(0, 500),
            ylim=(0, 500),
            xlabel="x (site)",
            ylabel="y (site)",
            title=label,
        )
        ax.set_aspect("equal")
    return fig


def regression(ax, x, y, title, label):
    r = pearsonr(x, y).statistic
    ax.scatter(x, y, color=TEAL, alpha=0.6, s=8, linewidths=0)
    domain = np.array([x.min(), x.max()])
    ax.plot(domain, np.polyval(np.polyfit(x, y, 1), domain), color=ORANGE)
    ax.set(xlabel=label, ylabel="Diffusion exponent", title=title)
    ax.text(0.04, 0.93, f"r = {r:.3f}", transform=ax.transAxes, va="top")


def paired_points(ax, values, labels, title):
    ax.plot([0, 1], values.T, "o-", color=TEAL, lw=0.7, alpha=0.35)
    ax.plot([0, 1], values.mean(0), "o-", color=ORANGE, lw=2)
    ax.set(
        xticks=[0, 1],
        xticklabels=labels,
        xlim=(-0.3, 1.3),
        title=title,
        ylabel="Diffusion exponent",
    )


def paired(d, s):
    fig, axes = layout(2, 4, "abcdefgh")
    for j, i in enumerate([0, 14]):
        online, rest = axes[0, 2 * j : 2 * j + 2]
        m = (2 + 2 * j) / 48
        heat(online, d[f"on_{i}"], len(d["path"]) / 1000, f"Run · m = {m:.3f}", "s")
        online.plot(
            np.arange(len(d["path"])) / 1000,
            128 * (d["path"] / (2 * np.pi) + 0.5),
            "w--",
            lw=0.8,
        )
        heat(rest, d[f"off_{i}"], 2, f"Replay · m = {m:.3f}", "s")
    new, old, session, rat = axes[1]
    _, _, amp, beta = np.loadtxt(OUT / "paired.csv", delimiter=",", skiprows=1).T
    regression(new, amp, beta, "CANNs · 120 pairs", "Sweep span (rad)")
    regression(old, *s["model"].T, "Published model", "Sweep span (a.u.)")
    regression(session, *s["sessions"].T, "CA1 · 53 sessions", "Sweep span (cm)")
    paired_points(rat, s["animals"], ["Short", "Long"], "CA1 · 9 rats")
    return fig


def activity(d, s):
    fig, axes = layout(2, 3, "abcdef")
    spikes, session, phase = axes[0]
    x, y, _ = d["samples"].T
    spikes.scatter(x, y, color=TEAL, s=2, alpha=0.1, linewidths=0, rasterized=True)
    spikes.plot([0, 65], np.polyval(np.polyfit(x, y, 1), [0, 65]), color=ORANGE)
    spikes.set(
        title=f"Simulation · r = {pearsonr(x, y).statistic:.3f}",
        xlabel="Step size (cm)",
        ylabel="Spike count",
    )
    data = s["activity"]
    session.errorbar(
        [4, 12, 20.5, 29, 37, 45.5],
        data.mean(0),
        yerr=data.std(0, ddof=1) / np.sqrt(len(data)),
        fmt="o-",
        capsize=3,
        color=TEAL,
    )
    session.set(
        title="CA1 · 53 sessions",
        xlabel="Step size (cm)",
        ylabel="Mean spike count ± SEM",
    )
    for y, c, l in zip(d["curves"], [TEAL, ORANGE], ["Rate", "Step"]):
        phase.plot(
            np.r_[d["phase"], 360 + d["phase"]],
            np.tile((y - y.min()) / np.ptp(y), 2),
            color=c,
            label=l,
        )
    phase.set(
        title=f"Peak separation · {d['separation']:.0f}°",
        xticks=[0, 180, 360, 540, 720],
        xlabel="Slow gamma phase (°)",
        ylabel="Normalised response",
        ylim=(-0.05, 1.32),
    )
    phase.legend(loc="upper center", ncol=2, handlelength=1)
    for ax, key, title, label, c in zip(
        axes[1],
        ["drive", "rate", "step"],
        ["Slow gamma input", "Population activity", "Replay motion"],
        ["Input (a.u.)", "Summed rate (a.u.)", "Step size (cm)"],
        [INK, TEAL, ORANGE],
    ):
        for t in range(19, 200, 25):
            ax.axvline(t, color="#b4c2ce", ls=":", lw=0.7)
        ax.plot(d[key][1200:1400], color=c)
        ax.set(title=title, ylabel=label, xlabel="Time (ms)", xlim=(0, 200))
    return fig


def states(d, s):
    fig, axes = layout(1, 4, "abcd")
    strong, moderate, steps, sleep = axes[0]
    runs = np.array([[field_blocks(path) for path in group] for group in d["traces"]])
    limit = 1.2 * np.abs(runs).max()
    for i, (ax, c, title) in enumerate(
        [(strong, ORANGE, "Strong adaptation"), (moderate, TEAL, "Moderate adaptation")]
    ):
        for xy in runs[i]:
            ax.plot(*xy.T, color=c, lw=0.8, alpha=0.7)
        # Both ensembles share a physical scale and the same plotting rectangle.
        box = ax.get_position()
        aspect = box.height * fig.get_figheight() / (box.width * fig.get_figwidth())
        ax.set(
            title=title,
            xlabel="x (rad)",
            ylabel="y (rad)",
            xlim=(-limit, limit),
            ylim=(-limit * aspect, limit * aspect),
        )
        ax.set_aspect("equal")
        steps.loglog(
            np.arange(1, 20) * 10,
            d["distance"][i].mean(0),
            "o-",
            color=c,
            label=f"β = {pooled(d['distance'][i]):.2f}",
        )
    steps.set(title="Displacement scaling", xlabel="Lag (ms)", ylabel="Mean step (rad)")
    steps.set_yticks([0.03, 0.1, 0.3, 0.6], labels=["0.03", "0.1", "0.3", "0.6"])
    steps.set_xticks([10, 20, 50, 100, 190], labels=["10", "20", "50", "100", "190"])
    steps.minorticks_off()
    steps.legend(loc="upper left", handlelength=1)
    paired_points(sleep, s["sleep"], ["Awake", "Sleep"], "CA1 · 53 sessions")
    sleep.axhline(0.5, color=INK, ls=":", lw=0.8)
    return fig


PLOTS = {
    "ring": ring,
    "phase": phase,
    "paired": paired,
    "activity": activity,
    "states": states,
}


def render(key):
    with np.load(OUT / f"{key}.npz") as data, np.load(OUT / "source.npz") as source:
        fig = PLOTS[key](data, source)
        path = OUT / f"figure{list(PLOTS).index(key) + 2}"
        for suffix in (".pdf", ".png"):
            fig.savefig(path.with_suffix(suffix), dpi=200)
        plt.close(fig)
        print(path.with_suffix(".pdf"))
    if key == "phase":
        phase_details()
    elif key == "activity":
        phase_locking()


def phase_details():
    """Compare the published curves and show three replay trajectories."""
    from phase_grid import published_slices

    fig, axes = layout(2, 3, "abcdef")
    with (
        np.load(OUT / "source.npz") as s,
        np.load(OUT / "phase.npz") as d,
    ):
        curves = published_slices(d["index"])
        for ax, k in zip(axes[0], ("mu", "gamma")):
            x, y, sd = s[k].T
            label = "μ" if k == "mu" else "γ"
            ax.errorbar(x, y, yerr=sd, fmt="o", color=TEAL, label="Source Data")
            ax.plot(x, curves[k], color=INK, lw=0.9, label="Refit")
            theory = 1 + 2 * x if k == "mu" else 1 + 0.5 / np.maximum(x, 0.01) ** 2
            ax.plot(x, np.minimum(theory, 2), ls="--", color=ORANGE, label="Eq. 4")
            ax.set(
                title="Published slice",
                xlabel=f"Fig. 3b coordinate {label}",
                ylabel="Displayed exponent",
                ylim=(0.9, 2.12),
            )
            ax.legend(loc="lower right" if k == "mu" else "lower left", handlelength=1)
        ax = axes[0, 2]
        ax.errorbar(
            d["adaptation_stre"],
            d["mean_dp"],
            yerr=d["std_dp"],
            fmt="o",
            color=TEAL,
            label="Archive",
        )
        ax.plot(*s["offset"].T, color=ORANGE, label="Source Data")
        ax.set(
            title="Published U–V offset",
            xlabel="Adaptation strength m",
            ylabel="Offset (a.u.)",
        )
        ax.legend(loc="upper left", handlelength=1)
    with np.load(OUT / "regimes.npz") as d:
        for ax, path, (mu, gamma) in zip(axes[1], d["paths"], d["coordinates"]):
            path = np.unwrap(path, axis=0)
            path -= path[0].copy()
            ax.scatter(
                *path.T, c=np.arange(len(path)), s=3, linewidths=0, cmap="viridis"
            )
            ax.set_aspect("equal", adjustable="datalim")
            ax.set(
                title=f"μ = {mu:g}, γ = {gamma:g}",
                xlabel="x displacement (rad)",
                ylabel="y displacement (rad)",
            )
    fig.savefig(OUT / "figure3-protocols.pdf")
    plt.close(fig)


def phase_locking():
    """Circular phase preferences and the snapshot/window comparison."""
    fig, axes = layout(1, 3, "abc")
    with np.load(OUT / "activity.npz") as d:
        angle = np.radians(d["phase"])
        for old, y, label, color in zip(
            axes[0, :2], d["curves"], ["Population rate", "Replay step"], [TEAL, ORANGE]
        ):
            pos = old.get_position()
            old.remove()
            ax = fig.add_axes(pos, projection="polar")
            ax.set_thetagrids([0, 90, 180, 270])
            ax.tick_params(axis="x", pad=0)
            ax.set_yticks([])
            ax.set_ylim(0, 1.05)
            curve = (y - y.min()) / np.ptp(y)
            preferred = np.angle(np.sum(y * np.exp(1j * angle))) % (2 * np.pi)
            ax.plot(np.r_[angle, angle[0]], np.r_[curve, curve[0]], color=color)
            ax.annotate(
                "",
                xy=(preferred, 0.9),
                xytext=(0, 0),
                arrowprops={"arrowstyle": "->", "color": color},
            )
            ax.set_title(f"{label} · {np.degrees(preferred):.0f}°", pad=6)
    values = np.genfromtxt(OUT / "activity-seeds.csv", names=True, delimiter=",")
    ax = axes[0, 2]
    ax.axhline(0, ls=":", lw=0.8, color=INK)
    ax.plot(values["seed"], values["r"], "o", color=TEAL, label="Snapshot")
    ax.plot(values["seed"], values["window_r"], "s", color=ORANGE, label="Window mean")
    ax.set(
        title="Spike count and step size",
        xlabel="Seed",
        xticks=values["seed"],
        ylabel="Pearson r",
    )
    ax.margins(y=0.35)
    ax.legend(loc="lower center", ncol=2, handlelength=0.6, columnspacing=0.7)
    fig.savefig(OUT / "figure5-controls.pdf")
    plt.close(fig)
