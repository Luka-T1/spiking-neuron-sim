"""STDP demo: one neuron learns to detect a repeating spike pattern hidden in noise.

``n_aff`` afferents fire Poisson background spikes at the same mean rate. A subset (the
*pattern afferents*) also emits a short volley with a fixed, frozen latency profile at the start of
some 100 ms windows, so only spike timing, not rate, distinguishes them. The postsynaptic leaky
integrate-and-fire neuron (with an exponentially decaying synaptic current) starts with weak random
weights and fires on noise as well as on the pattern. STDP strengthens the synapses whose spikes
reliably precede an output spike (the pattern afferents) and weakens the rest, so the neuron ends
up responding to the pattern and staying quiet on the noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .stdp import STDPRule, STDPSynapses

# Depression slightly stronger than potentiation keeps weights of uncorrelated inputs from growing.
DEMO_RULE = STDPRule(a_plus=0.01, a_minus=0.017, w_max=0.3)


@dataclass(frozen=True)
class PatternConfig:
    """Configuration of the pattern-learning demo (times in ms)."""

    n_aff: int = 50
    n_pattern: int = 15
    background_hz: float = 8.0
    window: int = 100
    pattern_prob: float = 0.5
    pattern_span: int = 4
    jitter: float = 1.0
    duration: int = 60_000
    tau_m: float = 20.0
    tau_s: float = 5.0
    v_thresh: float = 1.0
    t_ref: int = 2
    w_init: tuple[float, float] = (0.08, 0.16)
    seed: int = 1


@dataclass
class PatternResult:
    config: PatternConfig
    rule: STDPRule
    pattern_ids: np.ndarray
    initial_weights: np.ndarray
    final_weights: np.ndarray
    weight_history: np.ndarray  # (K, n_aff) snapshots
    history_times: np.ndarray  # (K,) ms
    post_spike_times: np.ndarray  # ms, during training
    pattern_onsets: np.ndarray  # ms, during training
    hit_rate_before: float  # P(spike within the pattern window), frozen weights
    hit_rate_after: float
    false_rate_before: float  # P(spike in a noise-only window), frozen weights
    false_rate_after: float

    @property
    def mask(self) -> np.ndarray:
        m = np.zeros(self.config.n_aff, dtype=bool)
        m[self.pattern_ids] = True
        return m

    @property
    def weight_change(self) -> np.ndarray:
        return self.final_weights - self.initial_weights

    def summary(self) -> dict[str, float]:
        m = self.mask
        return {
            "pattern_weight_before": float(self.initial_weights[m].mean()),
            "pattern_weight_after": float(self.final_weights[m].mean()),
            "background_weight_before": float(self.initial_weights[~m].mean()),
            "background_weight_after": float(self.final_weights[~m].mean()),
            "hit_rate_before": self.hit_rate_before,
            "hit_rate_after": self.hit_rate_after,
            "false_rate_before": self.false_rate_before,
            "false_rate_after": self.false_rate_after,
        }


def _make_inputs(
    cfg: PatternConfig,
    profile: np.ndarray,
    pattern_ids: np.ndarray,
    rng: np.random.Generator,
    steps: int,
    force: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Poisson background plus pattern volleys. Returns ``(spikes[T, n_aff], onsets)``."""
    # pattern afferents get a lower background rate so that every afferent fires at the same mean
    # rate and only the spike timing (not the rate) distinguishes the pattern
    rates = np.full(cfg.n_aff, cfg.background_hz)
    rates[pattern_ids] -= cfg.pattern_prob * 1000.0 / cfg.window
    spikes = rng.random((steps, cfg.n_aff)) < np.maximum(rates, 0.0) / 1000.0
    n_windows = steps // cfg.window
    present = (
        rng.random(n_windows) < cfg.pattern_prob if force is None else np.full(n_windows, force)
    )
    onsets = np.flatnonzero(present) * cfg.window
    for onset in onsets:
        lat = np.rint(profile + rng.normal(0.0, cfg.jitter, len(pattern_ids))).astype(int)
        t = np.clip(onset + lat, 0, steps - 1)
        spikes[t, pattern_ids] = True
    return spikes, onsets


def _run_neuron(
    cfg: PatternConfig,
    spikes: np.ndarray,
    weights: np.ndarray,
    rule: STDPRule | None = None,
    snapshot_every: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[int]]:
    """Drive the LIF neuron; learn with STDP when ``rule`` is given."""
    syn = STDPSynapses(rule or STDPRule(), weights)
    decay = np.exp(-1.0 / cfg.tau_m)
    decay_s = np.exp(-1.0 / cfg.tau_s)
    v, i_syn, refractory = 0.0, 0.0, 0
    post = []
    snaps: list[np.ndarray] = []
    snap_t: list[int] = []
    for k in range(spikes.shape[0]):
        s = spikes[k]
        i_syn = i_syn * decay_s + float(syn.weights[s].sum())
        v = v * decay + i_syn / cfg.tau_s
        fired = False
        if refractory > 0:
            refractory -= 1
            v = 0.0
        elif v >= cfg.v_thresh:
            fired, v, refractory = True, 0.0, cfg.t_ref
            post.append(k)
        if rule is not None:
            syn.step(s, fired)
            if snapshot_every and k % snapshot_every == 0:
                snaps.append(syn.weights.copy())
                snap_t.append(k)
    return syn.weights, np.asarray(post, dtype=float), snaps, snap_t


def evaluate_selectivity(
    cfg: PatternConfig,
    weights: np.ndarray,
    profile: np.ndarray,
    pattern_ids: np.ndarray,
    seed: int = 12345,
    steps: int = 20_000,
) -> tuple[float, float]:
    """Probability of an output spike in pattern windows and in noise-only windows (no learning)."""
    rng = np.random.default_rng(seed)
    out = []
    for force in (True, False):
        spikes, _ = _make_inputs(cfg, profile, pattern_ids, rng, steps, force=force)
        _, post, _, _ = _run_neuron(cfg, spikes, weights)
        n_windows = steps // cfg.window
        hit = np.zeros(n_windows, dtype=bool)
        if len(post):
            hit[(post // cfg.window).astype(int)] = True
        out.append(float(hit.mean()))
    return out[0], out[1]


def run_pattern_demo(
    cfg: PatternConfig | None = None, rule: STDPRule | None = None, n_snapshots: int = 120
) -> PatternResult:
    """Train one neuron with STDP on the repeating-pattern stream and measure selectivity."""
    cfg = cfg or PatternConfig()
    rule = rule or DEMO_RULE
    rng = np.random.default_rng(cfg.seed)

    pattern_ids = np.sort(rng.choice(cfg.n_aff, cfg.n_pattern, replace=False))
    profile = rng.uniform(0.0, cfg.pattern_span, cfg.n_pattern)
    w0 = rng.uniform(*cfg.w_init, cfg.n_aff)

    hit_b, false_b = evaluate_selectivity(cfg, w0, profile, pattern_ids)

    spikes, onsets = _make_inputs(cfg, profile, pattern_ids, rng, cfg.duration)
    w, post, snaps, snap_t = _run_neuron(
        cfg, spikes, w0, rule, snapshot_every=max(cfg.duration // n_snapshots, 1)
    )
    hit_a, false_a = evaluate_selectivity(cfg, w, profile, pattern_ids)

    return PatternResult(
        config=cfg,
        rule=rule,
        pattern_ids=pattern_ids,
        initial_weights=w0,
        final_weights=w,
        weight_history=np.asarray(snaps),
        history_times=np.asarray(snap_t, dtype=float),
        post_spike_times=post,
        pattern_onsets=onsets.astype(float),
        hit_rate_before=hit_b,
        hit_rate_after=hit_a,
        false_rate_before=false_b,
        false_rate_after=false_a,
    )
