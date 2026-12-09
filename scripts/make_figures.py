"""Regenerate the figures in docs/assets and print the numbers quoted in the README.

Usage: python scripts/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from spiking_neuron_sim.izhikevich import simulate_izhikevich
from spiking_neuron_sim.lif import LIFParams, lif_rate, simulate_lif
from spiking_neuron_sim.network import SpikingNetwork
from spiking_neuron_sim.pattern import PatternConfig, run_pattern_demo
from spiking_neuron_sim.plotting import (
    PATTERN,
    TRACE,
    membrane_traces,
    network_figure,
    raster_plot,
    stdp_figure,
)

ASSETS = Path(__file__).resolve().parent.parent / "docs" / "assets"
REGIMES = {
    "regular spiking": "rs",
    "fast spiking": "fs",
    "intrinsically bursting": "ib",
    "chattering": "ch",
}


def step(duration_ms: float, dt: float, amp: float = 10.0, delay: float = 20.0) -> np.ndarray:
    cur = np.full(round(duration_ms / dt), amp)
    cur[: round(delay / dt)] = 0.0
    return cur


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)

    cur = step(500, 0.25)
    regimes = {name: simulate_izhikevich(cur, preset) for name, preset in REGIMES.items()}
    membrane_traces(regimes, current=cur, suptitle="Izhikevich firing regimes, 10 pA step").savefig(
        ASSETS / "izhikevich_regimes.png", dpi=130
    )

    net = SpikingNetwork(seed=0).run(1000)
    network_figure(net).savefig(ASSETS / "network_raster.png", dpi=130)

    demo = run_pattern_demo(PatternConfig(seed=1))
    stdp_figure(demo).savefig(ASSETS / "stdp_learning.png", dpi=130)

    # hero image: three panels side by side
    fig = Figure(figsize=(14, 4.6), layout="constrained")
    ax_a, ax_b, ax_c = fig.subplots(1, 3, width_ratios=[1, 1.25, 1])
    for k, (name, res) in enumerate(regimes.items()):
        v = res.v[:, 0]
        ax_a.plot(res.t, v - 110.0 * k, color=TRACE, lw=0.8)
        ax_a.text(512, -110.0 * k - 55, name, fontsize=8, va="center")
    ax_a.set_xlim(0, 700)
    ax_a.set_yticks([])
    ax_a.set_xlabel("time (ms)")
    ax_a.set_title("Izhikevich regimes", loc="left", fontsize=11)
    raster_plot(ax_b, net.spikes, net.dt, n_exc=net.n_exc, max_neurons=300)
    ax_b.set_title("E/I network: 800 E (blue), 200 I (red)", loc="left", fontsize=11)
    colors = np.where(demo.mask, PATTERN, "#8a8f98")
    ax_c.bar(np.arange(demo.config.n_aff), demo.weight_change, color=colors, width=0.85)
    ax_c.axhline(0, color=TRACE, lw=0.8)
    ax_c.set_xlabel("afferent")
    ax_c.set_ylabel("weight change")
    ax_c.set_title("STDP: pattern inputs (green) win", loc="left", fontsize=11)
    fig.savefig(ASSETS / "demo.png", dpi=130)

    # numbers for the README
    print("LIF: current -> simulated vs analytical rate (Hz)")
    p = LIFParams()
    for i in (1.5, 2.0, 3.0, 4.0, 6.0):
        sim = simulate_lif(i, p, dt=0.1, duration=2000).rates()[0]
        print(f"  {i:.1f} nA: {sim:.1f} vs {lif_rate(i, p):.1f}")
    print("Izhikevich spikes in 1 s at I=10:")
    for name, preset in REGIMES.items():
        n = simulate_izhikevich(10.0, preset, duration=1000).spike_counts()[0]
        print(f"  {name}: {n}")
    print(f"Network: E {net.rate('exc'):.1f} Hz, I {net.rate('inh'):.1f} Hz")
    no_inh = SpikingNetwork(seed=0, inhibition=0.0).run(1000)
    print(f"Network without inhibition: E {no_inh.rate('exc'):.1f} Hz")
    for k, v in demo.summary().items():
        print(f"STDP {k}: {v:.3f}")
    ratio = (demo.final_weights[demo.mask] >= 0.99 * demo.rule.w_max).sum()
    print(f"STDP pattern synapses saturated at w_max: {ratio} of {demo.config.n_pattern}")
    print(
        f"STDP background synapses below 0.03: {(demo.final_weights[~demo.mask] < 0.03).mean():.2f}"
    )
    print(f"STDP output spikes during training: {len(demo.post_spike_times)}")


if __name__ == "__main__":
    main()
