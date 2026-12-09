"""Shared result container for single-compartment simulations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SimResult:
    """Time series produced by a simulation of ``N`` neurons for ``T`` steps.

    Attributes:
        t: Time axis in ms, shape ``(T,)``.
        v: Membrane potential in mV, shape ``(T, N)``. Spike steps are drawn at the peak value
            so that plots show the spike.
        spikes: Boolean spike matrix, shape ``(T, N)``.
        dt: Step size in ms.
    """

    t: np.ndarray
    v: np.ndarray
    spikes: np.ndarray
    dt: float

    @property
    def n_neurons(self) -> int:
        return self.spikes.shape[1]

    @property
    def duration(self) -> float:
        """Simulated time in ms."""
        return self.spikes.shape[0] * self.dt

    def column(self, neuron: int) -> SimResult:
        """The same simulation restricted to a single neuron."""
        sl = slice(neuron, neuron + 1)
        return SimResult(t=self.t, v=self.v[:, sl], spikes=self.spikes[:, sl], dt=self.dt)

    def spike_counts(self) -> np.ndarray:
        return self.spikes.sum(axis=0)

    def spike_times(self, neuron: int = 0) -> np.ndarray:
        """Spike times in ms of one neuron."""
        return self.t[self.spikes[:, neuron]]

    def rates(self) -> np.ndarray:
        """Mean firing rate in Hz for every neuron."""
        return self.spike_counts() / (self.duration / 1000.0)


def as_current(current: np.ndarray | float, steps: int | None = None) -> np.ndarray:
    """Normalise an input current to a 2-D array of shape ``(T, N)``."""
    arr = np.asarray(current, dtype=float)
    if arr.ndim == 0:
        if steps is None:
            raise ValueError("a scalar current needs an explicit number of steps")
        arr = np.full(steps, float(arr))
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError("current must have shape (T,) or (T, N)")
    return arr
