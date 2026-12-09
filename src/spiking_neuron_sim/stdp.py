"""Spike-timing-dependent plasticity (STDP) and a pattern-learning demo.

Pair-based STDP (Bi & Poo, 1998; Song, Miller & Abbott, 2000): a synapse is potentiated when the
presynaptic spike comes shortly *before* the postsynaptic spike and depressed when it comes
*after*::

    dw(dt) =  A_plus  exp(-dt / tau_plus)    for dt = t_post - t_pre > 0
    dw(dt) = -A_minus exp( dt / tau_minus)   for dt < 0

The online implementation keeps an exponentially decaying trace of presynaptic and
postsynaptic activity, which gives the same all-to-all pairing as the window above.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class STDPRule:
    """Parameters of an additive pair-based STDP rule with hard weight bounds."""

    a_plus: float = 0.012
    a_minus: float = 0.0132
    tau_plus: float = 20.0
    tau_minus: float = 20.0
    w_max: float = 1.0

    def window(self, delta_t: np.ndarray | float) -> np.ndarray:
        """Weight change for ``delta_t = t_post - t_pre`` in ms (before bounding)."""
        dt = np.asarray(delta_t, dtype=float)
        pot = self.a_plus * np.exp(-np.abs(dt) / self.tau_plus)
        dep = -self.a_minus * np.exp(-np.abs(dt) / self.tau_minus)
        return np.where(dt > 0, pot, np.where(dt < 0, dep, 0.0))


@dataclass
class STDPSynapses:
    """Plastic synapses from ``n_pre`` inputs onto one postsynaptic neuron."""

    rule: STDPRule
    weights: np.ndarray
    dt: float = 1.0
    pre_trace: np.ndarray = field(init=False)
    post_trace: float = field(init=False, default=0.0)

    def __post_init__(self) -> None:
        self.weights = np.asarray(self.weights, dtype=float).copy()
        self.pre_trace = np.zeros_like(self.weights)

    def step(self, pre_spikes: np.ndarray, post_spike: bool) -> None:
        """Advance traces by one step and apply the weight updates for this step's spikes."""
        r = self.rule
        self.pre_trace *= np.exp(-self.dt / r.tau_plus)
        self.post_trace *= np.exp(-self.dt / r.tau_minus)
        if post_spike:  # pre before post: potentiate in proportion to the pre trace
            self.weights += r.a_plus * self.pre_trace
        if pre_spikes.any():  # post before pre: depress in proportion to the post trace
            self.weights[pre_spikes] -= r.a_minus * self.post_trace
        # traces are updated after the weights so a coincident pair counts as neither
        self.pre_trace[pre_spikes] += 1.0
        if post_spike:
            self.post_trace += 1.0
        np.clip(self.weights, 0.0, r.w_max, out=self.weights)
