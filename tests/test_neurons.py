import itertools

import numpy as np
import pytest

from spiking_neuron_sim.izhikevich import (
    PRESETS,
    IzhikevichParams,
    get_preset,
    simulate_izhikevich,
)
from spiking_neuron_sim.lif import LIFParams, lif_rate, simulate_lif


def test_lif_silent_below_rheobase():
    p = LIFParams()
    res = simulate_lif(0.95 * p.rheobase, p, duration=1000)
    assert res.spike_counts()[0] == 0


def test_lif_fires_above_rheobase():
    p = LIFParams()
    res = simulate_lif(1.2 * p.rheobase, p, duration=1000)
    assert res.spike_counts()[0] > 0


def test_lif_rate_increases_with_current():
    currents = [1.6, 2.0, 3.0, 4.0, 6.0]
    rates = [simulate_lif(i, duration=1000).rates()[0] for i in currents]
    assert all(a < b for a, b in itertools.pairwise(rates))


def test_lif_matches_analytical_rate():
    for current in (2.0, 3.0, 5.0):
        sim = simulate_lif(current, duration=2000).rates()[0]
        assert sim == pytest.approx(lif_rate(current), rel=0.05)


def test_lif_refractory_period_limits_rate():
    p = LIFParams(t_ref=5.0)
    res = simulate_lif(50.0, p, duration=1000)
    isi = np.diff(res.spike_times(0))
    assert isi.min() >= p.t_ref - 1e-9
    assert res.rates()[0] <= 1000.0 / p.t_ref


def test_lif_population_columns_are_independent():
    current = np.column_stack([np.full(5000, 1.0), np.full(5000, 3.0)])
    res = simulate_lif(current, dt=0.1)
    counts = res.spike_counts()
    assert counts[0] == 0
    assert counts[1] > 0


def test_lif_requires_duration_for_scalar_current():
    with pytest.raises(ValueError):
        simulate_lif(2.0)


def test_izhikevich_rate_increases_with_current():
    counts = [simulate_izhikevich(i, "rs", duration=1000).spike_counts()[0] for i in (4, 8, 14, 20)]
    assert all(a < b for a, b in itertools.pairwise(counts))


def test_izhikevich_regime_spike_counts():
    """Spike counts for 1 s at I = 10 (generous bands around measured values)."""
    counts = {
        name: simulate_izhikevich(10.0, name, duration=1000).spike_counts()[0] for name in PRESETS
    }
    assert 15 <= counts["regular_spiking"] <= 32
    assert counts["fast_spiking"] > 1.5 * counts["regular_spiking"]
    assert counts["chattering"] > 2 * counts["regular_spiking"]
    assert counts["thalamo_cortical"] > counts["low_threshold_spiking"]


def test_regular_spiking_adapts():
    res = simulate_izhikevich(10.0, "rs", duration=1000)
    isi = np.diff(res.spike_times(0))
    assert isi[0] < isi[2]  # inter-spike intervals lengthen as u accumulates
    assert isi[-3:].mean() > 1.4 * isi[0]


def test_fast_spiking_does_not_adapt():
    res = simulate_izhikevich(10.0, "fs", duration=1000)
    isi = np.diff(res.spike_times(0))
    assert isi[-5:].mean() == pytest.approx(isi[:5].mean(), rel=0.25)


def test_intrinsically_bursting_has_bimodal_intervals():
    isi = np.diff(simulate_izhikevich(10.0, "ib", duration=1000).spike_times(0))
    assert isi.min() < 8.0  # spikes inside a burst
    assert isi.max() > 25.0  # pauses between bursts
    assert isi.max() > 4 * isi.min()


def test_preset_aliases_and_errors():
    assert get_preset("FS") == get_preset("fast_spiking")
    assert isinstance(get_preset("low-threshold-spiking"), IzhikevichParams)
    with pytest.raises(ValueError, match="unknown Izhikevich preset"):
        get_preset("nonsense")


def test_izhikevich_silent_without_input():
    res = simulate_izhikevich(0.0, "rs", duration=500)
    assert res.spike_counts()[0] == 0
    assert res.v.max() < 0
