"""A small spiking network with excitatory and inhibitory Izhikevich populations.

Follows the cortical network of Izhikevich (2003): excitatory cells are regular spiking with
some heterogeneity, inhibitory cells are fast spiking, excitatory synapses are weaker than the
inhibitory ones, and every neuron receives independent noisy thalamic drive.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .izhikevich import izhikevich_step


@dataclass
class NetworkResult:
    """Spikes and population activity of a network run (1 ms resolution)."""

    spikes: np.ndarray  # (T, N) bool, excitatory neurons first
    n_exc: int
    n_inh: int
    dt: float
    v_sample: np.ndarray  # (T, K) membrane potential of the first K recorded neurons
    sample_ids: np.ndarray

    @property
    def duration(self) -> float:
        return self.spikes.shape[0] * self.dt

    def rate(self, population: str = "all") -> float:
        """Mean firing rate in Hz per neuron of ``"exc"``, ``"inh"`` or ``"all"``."""
        block = {
            "exc": self.spikes[:, : self.n_exc],
            "inh": self.spikes[:, self.n_exc :],
            "all": self.spikes,
        }[population]
        return float(block.sum() / block.shape[1] / (self.duration / 1000.0))

    def population_rate(self, bin_ms: float = 5.0) -> np.ndarray:
        """Spikes per neuron per second in bins of ``bin_ms``."""
        per_bin = round(bin_ms / self.dt)
        n_bins = self.spikes.shape[0] // per_bin
        counts = self.spikes[: n_bins * per_bin].reshape(n_bins, per_bin, -1).sum(axis=(1, 2))
        return counts / self.spikes.shape[1] / (bin_ms / 1000.0)


class SpikingNetwork:
    """Excitatory/inhibitory network of Izhikevich neurons with fixed random weights.

    Args:
        n_exc: Number of excitatory neurons.
        n_inh: Number of inhibitory neurons.
        seed: Seed for the random number generator (weights, heterogeneity and noise).
        inhibition: Scale factor of the inhibitory synaptic weights. ``0`` removes inhibition.
        noise_exc: Standard deviation of the thalamic input to excitatory cells.
        noise_inh: Standard deviation of the thalamic input to inhibitory cells.
    """

    def __init__(
        self,
        n_exc: int = 800,
        n_inh: int = 200,
        seed: int = 0,
        inhibition: float = 1.0,
        noise_exc: float = 5.0,
        noise_inh: float = 2.0,
    ) -> None:
        if n_exc < 1 or n_inh < 0:
            raise ValueError("need at least one excitatory neuron and a non-negative n_inh")
        self.n_exc, self.n_inh = n_exc, n_inh
        self.n = n_exc + n_inh
        self.seed = seed
        self.noise_exc, self.noise_inh = noise_exc, noise_inh
        rng = np.random.default_rng(seed)
        self._rng = rng

        re, ri = rng.random(n_exc), rng.random(n_inh)
        self.a = np.concatenate([0.02 * np.ones(n_exc), 0.02 + 0.08 * ri])
        self.b = np.concatenate([0.2 * np.ones(n_exc), 0.25 - 0.05 * ri])
        self.c = np.concatenate([-65.0 + 15.0 * re**2, -65.0 * np.ones(n_inh)])
        self.d = np.concatenate([8.0 - 6.0 * re**2, 2.0 * np.ones(n_inh)])

        # weights[i, j] is the synapse from neuron j onto neuron i; paper values are for N = 1000
        scale = 1000.0 / self.n
        exc = 0.5 * rng.random((self.n, n_exc)) * scale
        inh = -inhibition * rng.random((self.n, n_inh)) * scale
        self.weights = np.hstack([exc, inh])

    def run(self, duration: float = 1000.0, n_record: int = 4) -> NetworkResult:
        """Simulate ``duration`` ms with a 1 ms step (two 0.5 ms sub-steps for ``v``)."""
        steps = round(duration)
        rng = np.random.default_rng(self.seed + 1)
        v = np.full(self.n, -65.0)
        u = self.b * v
        spikes = np.zeros((steps, self.n), dtype=bool)
        sample_ids = np.unique(
            np.linspace(0, self.n_exc - 1, max(n_record - 1, 1)).round().astype(int).tolist()
            + ([self.n_exc] if self.n_inh and n_record > 1 else [])
        )
        v_sample = np.empty((steps, len(sample_ids)))
        sigma = np.concatenate(
            [np.full(self.n_exc, self.noise_exc), np.full(self.n_inh, self.noise_inh)]
        )
        fired = np.zeros(self.n, dtype=bool)

        for k in range(steps):
            drive = sigma * rng.standard_normal(self.n) + self.weights @ fired
            v, u, fired = izhikevich_step(
                v, u, drive, self.a, self.b, self.c, self.d, dt=1.0, substeps=2
            )
            spikes[k] = fired
            sample = np.where(fired, 30.0, v)
            v_sample[k] = sample[sample_ids]

        return NetworkResult(
            spikes=spikes,
            n_exc=self.n_exc,
            n_inh=self.n_inh,
            dt=1.0,
            v_sample=v_sample,
            sample_ids=sample_ids,
        )
