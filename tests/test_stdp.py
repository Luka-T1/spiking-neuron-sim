import numpy as np
import pytest

from spiking_neuron_sim.pattern import PatternConfig, run_pattern_demo
from spiking_neuron_sim.stdp import STDPRule, STDPSynapses


def run_pair(rule, t_pre, t_post, w0=0.5, steps=200):
    """Play one pre spike and one post spike (1 ms steps) and return the final weight."""
    syn = STDPSynapses(rule, np.array([w0]))
    for k in range(steps):
        syn.step(np.array([k == t_pre]), k == t_post)
    return float(syn.weights[0])


def test_window_sign_pre_before_post_potentiates():
    rule = STDPRule()
    assert rule.window(5.0) > 0
    assert rule.window(-5.0) < 0
    assert rule.window(0.0) == 0


def test_window_decays_with_interval():
    rule = STDPRule()
    assert rule.window(2.0) > rule.window(20.0) > rule.window(80.0) > 0
    assert rule.window(-2.0) < rule.window(-20.0) < rule.window(-80.0) < 0


def test_online_pre_before_post_increases_weight():
    assert run_pair(STDPRule(), t_pre=10, t_post=15) > 0.5


def test_online_post_before_pre_decreases_weight():
    assert run_pair(STDPRule(), t_pre=15, t_post=10) < 0.5


def test_online_update_matches_window():
    rule = STDPRule()
    for delta in (3, 8, 15):
        dw = run_pair(rule, t_pre=20, t_post=20 + delta) - 0.5
        assert dw == pytest.approx(rule.window(delta), rel=1e-9)
        dw = run_pair(rule, t_pre=20 + delta, t_post=20) - 0.5
        assert dw == pytest.approx(rule.window(-delta), rel=1e-9)


def test_weights_stay_within_bounds():
    rule = STDPRule(a_plus=0.2, a_minus=0.2, w_max=1.0)
    syn = STDPSynapses(rule, np.array([0.5, 0.5]))
    for k in range(400):
        syn.step(np.array([k % 4 == 0, k % 4 == 1]), k % 4 == 2)
    assert syn.weights.min() >= 0.0
    assert syn.weights.max() <= rule.w_max


def test_only_active_synapses_change():
    syn = STDPSynapses(STDPRule(), np.array([0.5, 0.5, 0.5]))
    for k in range(50):
        syn.step(np.array([k == 10, False, False]), k == 14)
    assert syn.weights[0] > 0.5
    assert syn.weights[1] == pytest.approx(0.5)  # silent synapse unchanged
    assert syn.weights[2] == pytest.approx(0.5)


@pytest.fixture(scope="module")
def demo():
    return run_pattern_demo(PatternConfig(duration=40_000, seed=2))


def test_demo_pattern_synapses_win_over_background(demo):
    s = demo.summary()
    assert s["pattern_weight_after"] > 3 * s["background_weight_after"]
    assert s["pattern_weight_after"] > s["pattern_weight_before"]
    assert s["background_weight_after"] < 0.5 * s["background_weight_before"]


def test_demo_neuron_becomes_selective(demo):
    assert demo.false_rate_before > 0.5
    assert demo.false_rate_after < 0.1
    assert demo.hit_rate_after > 0.9


def test_demo_records_weight_history(demo):
    assert demo.weight_history.shape[1] == demo.config.n_aff
    assert np.allclose(demo.weight_history[-1], demo.final_weights, atol=0.05)
    assert len(demo.history_times) == len(demo.weight_history)


def test_demo_is_deterministic():
    cfg = PatternConfig(duration=5_000, seed=4)
    a, b = run_pattern_demo(cfg), run_pattern_demo(cfg)
    assert np.array_equal(a.final_weights, b.final_weights)
