"""Izhikevich neuron (Izhikevich, 2003).

Two-variable model that reproduces many cortical firing patterns at the cost of a LIF::

    dv/dt = 0.04 v^2 + 5 v + 140 - u + I
    du/dt = a (b v - u)
    if v >= 30 mV:  v <- c,  u <- u + d

The recovery variable ``u`` and the reset ``(c, d)`` shape the firing regime.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .common import SimResult, as_current

V_SPIKE = 30.0  # mV, spike cut-off


@dataclass(frozen=True)
class IzhikevichParams:
    """Dimensionless ``a, b, c, d`` parameters of the Izhikevich model."""

    a: float
    b: float
    c: float
    d: float


# Parameters from Izhikevich (2003), Fig. 2.
PRESETS: dict[str, IzhikevichParams] = {
    "regular_spiking": IzhikevichParams(0.02, 0.2, -65.0, 8.0),
    "intrinsically_bursting": IzhikevichParams(0.02, 0.2, -55.0, 4.0),
    "chattering": IzhikevichParams(0.02, 0.2, -50.0, 2.0),
    "fast_spiking": IzhikevichParams(0.1, 0.2, -65.0, 2.0),
    "low_threshold_spiking": IzhikevichParams(0.02, 0.25, -65.0, 2.0),
    "thalamo_cortical": IzhikevichParams(0.02, 0.25, -65.0, 0.05),
    "resonator": IzhikevichParams(0.1, 0.26, -65.0, 2.0),
}

ALIASES = {
    "rs": "regular_spiking",
    "ib": "intrinsically_bursting",
    "ch": "chattering",
    "fs": "fast_spiking",
    "lts": "low_threshold_spiking",
    "tc": "thalamo_cortical",
    "rz": "resonator",
}


def get_preset(name: str) -> IzhikevichParams:
    """Look up a preset by full name or short alias (``rs``, ``fs``, ``ib``, ``ch``, ...)."""
    key = name.lower().replace("-", "_")
    key = ALIASES.get(key, key)
    try:
        return PRESETS[key]
    except KeyError:
        valid = ", ".join(sorted(PRESETS) + sorted(ALIASES))
        raise ValueError(f"unknown Izhikevich preset {name!r}; choose from: {valid}") from None


def izhikevich_step(
    v: np.ndarray,
    u: np.ndarray,
    current: np.ndarray | float,
    a: np.ndarray | float,
    b: np.ndarray | float,
    c: np.ndarray | float,
    d: np.ndarray | float,
    dt: float,
    substeps: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Advance the model by one Euler step and apply the spike reset.

    ``v`` is integrated in ``substeps`` smaller steps (the original paper uses two 0.5 ms
    sub-steps per 1 ms) while ``u`` takes one full step.

    Returns the new ``(v, u)`` and a boolean array of neurons that fired in this step. ``v`` holds
    the post-reset value; the pre-reset value is not returned.
    """
    h = dt / substeps
    for _ in range(substeps):
        v = v + h * (0.04 * v * v + 5.0 * v + 140.0 - u + current)
    u = u + dt * a * (b * v - u)
    fired = v >= V_SPIKE
    v = np.where(fired, c, v)
    u = np.where(fired, u + d, u)
    return v, u, fired


def simulate_izhikevich(
    current: np.ndarray | float,
    params: IzhikevichParams | str = "regular_spiking",
    dt: float = 0.25,
    duration: float | None = None,
) -> SimResult:
    """Simulate independent Izhikevich neurons that share one parameter set.

    Args:
        current: Input, shape ``(T,)``, ``(T, N)`` or a scalar (then ``duration`` is required).
        params: An :class:`IzhikevichParams` or a preset name such as ``"fast_spiking"``.
        dt: Step in ms.
        duration: Simulated time in ms, only needed for a scalar current.
    """
    if isinstance(params, str):
        params = get_preset(params)
    steps = None if duration is None else round(duration / dt)
    cur = as_current(current, steps)
    n_steps, n = cur.shape

    v = np.full(n, -65.0)
    u = params.b * v
    v_out = np.empty((n_steps, n))
    spikes = np.zeros((n_steps, n), dtype=bool)

    for k in range(n_steps):
        v_new, u, fired = izhikevich_step(v, u, cur[k], params.a, params.b, params.c, params.d, dt)
        spikes[k] = fired
        v_out[k] = np.where(fired, V_SPIKE, v_new)
        v = v_new

    return SimResult(t=np.arange(n_steps) * dt, v=v_out, spikes=spikes, dt=dt)
