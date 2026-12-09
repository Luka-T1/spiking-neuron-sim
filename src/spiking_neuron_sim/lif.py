"""Leaky integrate-and-fire (LIF) neuron.

Membrane equation (forward Euler)::

    tau_m dV/dt = -(V - V_rest) + R I(t)

When ``V`` reaches ``v_thresh`` the neuron emits a spike, ``V`` is reset to ``v_reset`` and the
neuron is silent for ``t_ref`` ms.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .common import SimResult, as_current

V_PEAK = 20.0  # mV, only used to draw spikes in recorded traces


@dataclass(frozen=True)
class LIFParams:
    """Parameters of a LIF neuron (mV, ms, MOhm, nA)."""

    tau_m: float = 20.0
    v_rest: float = -65.0
    v_reset: float = -65.0
    v_thresh: float = -50.0
    r_m: float = 10.0
    t_ref: float = 2.0

    @property
    def rheobase(self) -> float:
        """Smallest constant current (nA) that makes the neuron fire."""
        return (self.v_thresh - self.v_rest) / self.r_m


def lif_rate(current: float, params: LIFParams = LIFParams()) -> float:
    """Analytical firing rate in Hz for a constant current (nA)."""
    v_inf = params.v_rest + params.r_m * current
    if v_inf <= params.v_thresh:
        return 0.0
    period = params.t_ref + params.tau_m * math.log(
        (v_inf - params.v_reset) / (v_inf - params.v_thresh)
    )
    return 1000.0 / period


def simulate_lif(
    current: np.ndarray | float,
    params: LIFParams = LIFParams(),
    dt: float = 0.1,
    duration: float | None = None,
) -> SimResult:
    """Simulate independent LIF neurons driven by ``current``.

    Args:
        current: Input in nA, shape ``(T,)`` for one neuron, ``(T, N)`` for ``N`` neurons, or a
            scalar (then ``duration`` is required).
        params: Neuron parameters.
        dt: Step in ms.
        duration: Simulated time in ms, only needed for a scalar current.
    """
    steps = None if duration is None else round(duration / dt)
    cur = as_current(current, steps)
    n_steps, n = cur.shape
    ref_steps = round(params.t_ref / dt)

    v = np.full(n, params.v_rest)
    refractory = np.zeros(n, dtype=int)
    v_out = np.empty((n_steps, n))
    spikes = np.zeros((n_steps, n), dtype=bool)

    for k in range(n_steps):
        active = refractory == 0
        dv = (-(v - params.v_rest) + params.r_m * cur[k]) * (dt / params.tau_m)
        v = np.where(active, v + dv, params.v_reset)
        refractory = np.maximum(refractory - 1, 0)
        fired = active & (v >= params.v_thresh)
        spikes[k] = fired
        v_out[k] = np.where(fired, V_PEAK, v)
        v = np.where(fired, params.v_reset, v)
        refractory = np.where(fired, ref_steps, refractory)

    return SimResult(t=np.arange(n_steps) * dt, v=v_out, spikes=spikes, dt=dt)
