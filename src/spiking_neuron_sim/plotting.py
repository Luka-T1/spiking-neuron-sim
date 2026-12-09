"""Matplotlib figures: rasters, membrane traces and STDP weight changes.

Figures are built with :class:`matplotlib.figure.Figure` directly (no ``pyplot``), so no GUI
backend is needed and everything works on headless machines.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .common import SimResult
from .network import NetworkResult
from .pattern import PatternResult

EXC = "#2f6fdb"
INH = "#d9534f"
PATTERN = "#1a9850"
BACKGROUND = "#8a8f98"
TRACE = "#222831"


def raster_plot(
    ax: Axes,
    spikes: np.ndarray,
    dt: float = 1.0,
    n_exc: int | None = None,
    max_neurons: int | None = None,
) -> None:
    """Draw a spike raster. Neurons ``< n_exc`` are drawn blue, the rest red.

    Args:
        ax: Target axes.
        spikes: Boolean matrix of shape ``(T, N)``.
        dt: Step in ms.
        n_exc: Number of excitatory neurons (the first ``n_exc`` columns). ``None`` colours all
            neurons as excitatory.
        max_neurons: Optionally show only a subset, keeping the excitatory/inhibitory ratio.
    """
    n = spikes.shape[1]
    n_exc = n if n_exc is None else n_exc
    shown = np.arange(n)
    if max_neurons is not None and max_neurons < n:
        n_inh = n - n_exc
        k_inh = round(max_neurons * n_inh / n)
        shown = np.concatenate(
            [
                np.linspace(0, n_exc - 1, max_neurons - k_inh).astype(int),
                np.linspace(n_exc, n - 1, k_inh).astype(int) if k_inh else np.array([], int),
            ]
        )
    t_idx, col = np.nonzero(spikes[:, shown])
    rows = col
    is_exc = shown[col] < n_exc
    ax.scatter(t_idx[is_exc] * dt, rows[is_exc], s=1.5, c=EXC, marker="|", linewidths=0.6)
    ax.scatter(t_idx[~is_exc] * dt, rows[~is_exc], s=1.5, c=INH, marker="|", linewidths=0.6)
    ax.set_xlim(0, spikes.shape[0] * dt)
    ax.set_ylim(-1, len(shown))
    ax.set_ylabel("neuron")
    ax.set_xlabel("time (ms)")


def membrane_traces(
    results: Mapping[str, SimResult],
    current: np.ndarray | None = None,
    neuron: int = 0,
    suptitle: str | None = None,
) -> Figure:
    """One membrane-potential panel per labelled result, plus the input current if given."""
    n_rows = len(results) + (current is not None)
    fig = Figure(figsize=(8, 1.7 * n_rows + 0.6), layout="constrained")
    axes = np.atleast_1d(fig.subplots(n_rows, 1, sharex=True))
    row = 0
    if current is not None:
        first = next(iter(results.values()))
        cur = np.asarray(current)
        cur = cur[:, neuron] if cur.ndim == 2 else cur
        axes[row].plot(first.t, cur, color=BACKGROUND, lw=1.2)
        axes[row].set_ylabel("input I")
        row += 1
    for label, res in results.items():
        ax = axes[row]
        ax.plot(res.t, res.v[:, neuron], color=TRACE, lw=0.9)
        ax.set_ylabel("V (mV)")
        ax.set_title(f"{label} ({len(res.spike_times(neuron))} spikes)", loc="left", fontsize=9)
        row += 1
    axes[-1].set_xlabel("time (ms)")
    if suptitle:
        fig.suptitle(suptitle)
    return fig


def network_figure(result: NetworkResult, bin_ms: float = 5.0, max_neurons: int = 400) -> Figure:
    """Raster plus population rate of an excitatory/inhibitory network."""
    fig = Figure(figsize=(9, 6), layout="constrained")
    ax_r, ax_p = fig.subplots(2, 1, sharex=True, height_ratios=[3, 1])
    raster_plot(ax_r, result.spikes, result.dt, n_exc=result.n_exc, max_neurons=max_neurons)
    ax_r.set_xlabel("")
    ax_r.set_title(
        f"E/I network: {result.n_exc} excitatory (blue), {result.n_inh} inhibitory (red); "
        f"E {result.rate('exc'):.1f} Hz, I {result.rate('inh'):.1f} Hz",
        loc="left",
        fontsize=10,
    )
    rate = result.population_rate(bin_ms)
    ax_p.plot(np.arange(len(rate)) * bin_ms + bin_ms / 2, rate, color=TRACE, lw=1.0)
    ax_p.set_ylabel("rate (Hz)")
    ax_p.set_xlabel("time (ms)")
    return fig


def stdp_window_plot(ax: Axes, a_plus: float, a_minus: float, tau_plus: float, tau_minus: float):
    """Draw the STDP window ``dw(t_post - t_pre)``."""
    d = np.linspace(-80, 80, 801)
    dw = np.where(d > 0, a_plus * np.exp(-d / tau_plus), -a_minus * np.exp(d / tau_minus))
    ax.plot(d[d < 0], dw[d < 0], color=INH, lw=2)
    ax.plot(d[d > 0], dw[d > 0], color=PATTERN, lw=2)
    ax.axhline(0, color=BACKGROUND, lw=0.8)
    ax.axvline(0, color=BACKGROUND, lw=0.8)
    ax.set_xlabel("t_post - t_pre (ms)")
    ax.set_ylabel("weight change")
    ax.set_title("STDP window", loc="left", fontsize=10)


def stdp_figure(res: PatternResult) -> Figure:
    """Four panels: STDP window, weight trajectories, per-synapse weight change, selectivity."""
    fig = Figure(figsize=(10, 7), layout="constrained")
    (ax_w, ax_h), (ax_d, ax_s) = fig.subplots(2, 2)
    r, mask = res.rule, res.mask

    stdp_window_plot(ax_w, r.a_plus, r.a_minus, r.tau_plus, r.tau_minus)

    t = res.history_times / 1000.0
    for i in np.flatnonzero(~mask):
        ax_h.plot(t, res.weight_history[:, i], color=BACKGROUND, lw=0.5, alpha=0.5)
    for i in np.flatnonzero(mask):
        ax_h.plot(t, res.weight_history[:, i], color=PATTERN, lw=0.9, alpha=0.8)
    ax_h.set_xlabel("training time (s)")
    ax_h.set_ylabel("synaptic weight")
    ax_h.set_title("Weights during learning (green: pattern inputs)", loc="left", fontsize=10)

    order = np.arange(res.config.n_aff)
    ax_d.bar(order, res.weight_change, color=np.where(mask, PATTERN, BACKGROUND), width=0.85)
    ax_d.axhline(0, color=TRACE, lw=0.8)
    ax_d.set_xlabel("afferent")
    ax_d.set_ylabel("final - initial weight")
    ax_d.set_title("Weight change per synapse", loc="left", fontsize=10)

    x = np.arange(2)
    width = 0.35
    ax_s.bar(x - width / 2, [res.hit_rate_before, res.false_rate_before], width, color="#b8bcc4")
    ax_s.bar(x + width / 2, [res.hit_rate_after, res.false_rate_after], width, color=EXC)
    ax_s.set_xticks(x, ["pattern window", "noise-only window"])
    ax_s.set_ylim(0, 1.05)
    ax_s.set_ylabel("P(output spike in window)")
    ax_s.set_title("Selectivity before (grey) and after (blue) learning", loc="left", fontsize=10)
    return fig


def regimes_figure(
    results: Mapping[str, SimResult], current: np.ndarray, suptitle: str | None = None
) -> Figure:
    """Compare Izhikevich firing regimes under the same input."""
    return membrane_traces(results, current=current, suptitle=suptitle)
