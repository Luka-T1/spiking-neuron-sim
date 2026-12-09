"""Generate docs/assets/social-preview.png (1280x640, dark background).

Usage: python scripts/make_social_preview.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from spiking_neuron_sim.izhikevich import simulate_izhikevich

BG = "#0d1117"
FG = "#e6edf3"
MUTED = "#8b949e"
ACCENT = "#58a6ff"
OUT = Path(__file__).resolve().parent.parent / "docs" / "assets" / "social-preview.png"

NAME = "spiking-neuron-sim"
PITCH = "LIF and Izhikevich neurons, E/I networks and STDP learning in NumPy"


def main() -> None:
    fig = Figure(figsize=(12.8, 6.4), dpi=100, facecolor=BG)
    fig.text(0.07, 0.62, NAME, color=FG, fontsize=52, fontweight="bold", va="center")
    fig.text(0.07, 0.48, PITCH, color=MUTED, fontsize=21, va="center")

    cur = np.full(1600, 10.0)
    cur[:80] = 0.0
    x0 = 0.07
    for k, (preset, color) in enumerate(
        (("rs", ACCENT), ("fs", "#3fb950"), ("ib", "#d29922"), ("ch", "#f778ba"))
    ):
        res = simulate_izhikevich(cur, preset)
        a = fig.add_axes((x0 + k * 0.2225, 0.1, 0.2, 0.2), facecolor=BG)
        a.plot(res.t, res.v[:, 0], color=color, lw=1.0)
        a.set_xlim(0, 250)
        a.axis("off")
    fig.savefig(OUT, dpi=100, facecolor=BG)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
