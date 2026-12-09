import numpy as np
import pytest

from spiking_neuron_sim.network import SpikingNetwork


@pytest.fixture(scope="module")
def result():
    return SpikingNetwork(n_exc=200, n_inh=50, seed=3).run(500)


def test_shapes(result):
    assert result.spikes.shape == (500, 250)
    assert result.v_sample.shape[0] == 500
    assert result.n_exc == 200
    assert result.n_inh == 50


def test_network_is_active_but_not_saturated(result):
    assert 1.0 < result.rate("exc") < 40.0
    assert 1.0 < result.rate("inh") < 80.0


def test_same_seed_is_deterministic():
    a = SpikingNetwork(n_exc=40, n_inh=10, seed=7).run(100)
    b = SpikingNetwork(n_exc=40, n_inh=10, seed=7).run(100)
    assert np.array_equal(a.spikes, b.spikes)


def test_different_seeds_differ():
    a = SpikingNetwork(n_exc=40, n_inh=10, seed=1).run(100)
    b = SpikingNetwork(n_exc=40, n_inh=10, seed=2).run(100)
    assert not np.array_equal(a.spikes, b.spikes)


def test_inhibition_lowers_excitatory_rate():
    with_inh = SpikingNetwork(n_exc=160, n_inh=40, seed=5).run(400).rate("exc")
    without = SpikingNetwork(n_exc=160, n_inh=40, seed=5, inhibition=0.0).run(400).rate("exc")
    assert without > 2 * with_inh


def test_weight_signs_follow_dale_law():
    net = SpikingNetwork(n_exc=30, n_inh=10, seed=0)
    assert (net.weights[:, :30] >= 0).all()
    assert (net.weights[:, 30:] <= 0).all()


def test_population_rate_integrates_to_mean_rate(result):
    pop = result.population_rate(bin_ms=5.0)
    assert pop.mean() == pytest.approx(result.rate("all"), rel=1e-6)


def test_invalid_sizes_rejected():
    with pytest.raises(ValueError):
        SpikingNetwork(n_exc=0, n_inh=5)
