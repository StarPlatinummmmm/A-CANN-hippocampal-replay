"""Synchronized replay examples from the same simulations as Figure 2."""

from pathlib import Path

import numpy as np
from PIL import Image

from plates import TEAL, heat, layout, plt


def replay_movie(out):
    with np.load(out / "ring.npz") as data:
        rates = data["rates"]
    fig, axes = layout(2, 3, "abcdef")
    fig.set_size_inches(210 / 25.4, 108 / 25.4)
    fig.set_dpi(128)
    lines, cursors = [], []
    for col, (strength, gain) in enumerate(
        zip(["Weak", "Moderate", "Strong"], [0.0, 1.5, 3.5])
    ):
        profile, raster = axes[:, col]
        profile.set(
            title=f"{strength} adaptation",
            xlim=(0, 128),
            ylim=(0, 3.4),
            xticks=[0, 64, 128],
            xlabel="Cell index",
            ylabel="Rate (a.u. × 10³)",
        )
        (line,) = profile.plot(rates[col, 0] * 1000, color=TEAL, lw=1.7)
        lines.append(line)
        heat(raster, rates[col], 200, f"m = {gain / 48:.3f}")
        cursors.append(raster.axvline(0, color="white", lw=1.2))
    frames = []
    for idx in np.linspace(0, rates.shape[1] - 1, 72, dtype=int):
        for line, cursor, r in zip(lines, cursors, rates):
            line.set_ydata(1000 * r[idx])
            cursor.set_xdata([idx * 0.1] * 2)
        fig.canvas.draw()
        rgb = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
        if not frames:
            palette = rgb.quantize(colors=128)
        frames.append(rgb.quantize(palette=palette, dither=Image.Dither.NONE))
    plt.close(fig)
    frames[0].save(
        out / "replay.gif", save_all=True, append_images=frames[1:], duration=70, loop=0
    )


if __name__ == "__main__":
    replay_movie(Path(__file__).resolve().parent / "results")
