"""Save and load simulation results as ``.npz`` files so ``plot`` can render them later."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .common import SimResult
from .network import NetworkResult
from .pattern import PatternConfig, PatternResult
from .stdp import STDPRule

Result = SimResult | NetworkResult | PatternResult


def save_neuron(path: str | Path, res: SimResult, current: np.ndarray, labels: list[str]) -> None:
    """Save a (possibly multi-neuron) run; column ``i`` of ``res`` is called ``labels[i]``."""
    np.savez_compressed(
        path,
        kind="neuron",
        labels=np.array(labels),
        t=res.t,
        v=res.v,
        spikes=res.spikes,
        dt=res.dt,
        current=np.asarray(current, dtype=float),
    )


def save_network(path: str | Path, res: NetworkResult) -> None:
    np.savez_compressed(
        path,
        kind="network",
        spikes=res.spikes,
        n_exc=res.n_exc,
        n_inh=res.n_inh,
        dt=res.dt,
        v_sample=res.v_sample,
        sample_ids=res.sample_ids,
    )


def save_pattern(path: str | Path, res: PatternResult) -> None:
    np.savez_compressed(
        path,
        kind="stdp",
        config=json.dumps(asdict(res.config)),
        rule=json.dumps(asdict(res.rule)),
        pattern_ids=res.pattern_ids,
        initial_weights=res.initial_weights,
        final_weights=res.final_weights,
        weight_history=res.weight_history,
        history_times=res.history_times,
        post_spike_times=res.post_spike_times,
        pattern_onsets=res.pattern_onsets,
        rates=np.array(
            [res.hit_rate_before, res.hit_rate_after, res.false_rate_before, res.false_rate_after]
        ),
    )


def load(path: str | Path) -> tuple[str, Result, dict]:
    """Load a result file. Returns ``(kind, result, extras)``."""
    with np.load(path, allow_pickle=False) as z:
        kind = str(z["kind"])
        if kind == "neuron":
            res = SimResult(t=z["t"], v=z["v"], spikes=z["spikes"], dt=float(z["dt"]))
            extras = {
                "labels": [str(x) for x in z["labels"]],
                "current": z["current"],
            }
            return kind, res, extras
        if kind == "network":
            net = NetworkResult(
                spikes=z["spikes"],
                n_exc=int(z["n_exc"]),
                n_inh=int(z["n_inh"]),
                dt=float(z["dt"]),
                v_sample=z["v_sample"],
                sample_ids=z["sample_ids"],
            )
            return kind, net, {}
        if kind == "stdp":
            cfg = json.loads(str(z["config"]))
            cfg["w_init"] = tuple(cfg["w_init"])
            hb, ha, fb, fa = (float(x) for x in z["rates"])
            pat = PatternResult(
                config=PatternConfig(**cfg),
                rule=STDPRule(**json.loads(str(z["rule"]))),
                pattern_ids=z["pattern_ids"],
                initial_weights=z["initial_weights"],
                final_weights=z["final_weights"],
                weight_history=z["weight_history"],
                history_times=z["history_times"],
                post_spike_times=z["post_spike_times"],
                pattern_onsets=z["pattern_onsets"],
                hit_rate_before=hb,
                hit_rate_after=ha,
                false_rate_before=fb,
                false_rate_after=fa,
            )
            return kind, pat, {}
    raise ValueError(f"{path}: unknown result kind {kind!r}")
