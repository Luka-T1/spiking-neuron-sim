"""Command-line interface: ``simulate``, ``stdp-demo`` and ``plot``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import __version__, serialization
from .izhikevich import PRESETS, get_preset, simulate_izhikevich
from .lif import LIFParams, lif_rate, simulate_lif
from .network import SpikingNetwork
from .pattern import PatternConfig, run_pattern_demo
from .plotting import membrane_traces, network_figure, stdp_figure


def _step_current(amplitude: float, duration: float, dt: float, delay: float) -> np.ndarray:
    steps = round(duration / dt)
    cur = np.full(steps, float(amplitude))
    cur[: round(delay / dt)] = 0.0
    return cur


def _simulate(args: argparse.Namespace) -> int:
    out = Path(args.out)
    if args.model == "network":
        net = SpikingNetwork(
            n_exc=args.n_exc, n_inh=args.n_inh, seed=args.seed, inhibition=args.inhibition
        )
        res = net.run(args.duration)
        serialization.save_network(out, res)
        print(
            f"network {args.n_exc}E/{args.n_inh}I, {args.duration:g} ms: "
            f"E {res.rate('exc'):.2f} Hz, I {res.rate('inh'):.2f} Hz"
        )
        fig = network_figure(res) if args.plot else None
    else:
        is_lif = args.model == "lif"
        dt = args.dt if args.dt else (0.1 if is_lif else 0.25)
        cur = _step_current(args.current, args.duration, dt, args.delay)
        if is_lif:
            res = simulate_lif(cur, LIFParams(), dt=dt)
            labels = ["LIF"]
            print(f"LIF analytical rate for I={args.current:g}: {lif_rate(args.current):.1f} Hz")
        else:
            names = [n.strip() for n in args.preset.split(",") if n.strip()]
            cols = [simulate_izhikevich(cur, get_preset(n), dt=dt) for n in names]
            res = cols[0]
            res.v = np.hstack([c.v for c in cols])
            res.spikes = np.hstack([c.spikes for c in cols])
            labels = names
        for i, label in enumerate(labels):
            print(f"{label}: {int(res.spike_counts()[i])} spikes, {res.rates()[i]:.1f} Hz")
        serialization.save_neuron(out, res, cur, labels)
        fig = (
            membrane_traces({lab: res.column(i) for i, lab in enumerate(labels)}, current=cur)
            if args.plot
            else None
        )
    print(f"wrote {out}")
    if fig is not None:
        fig.savefig(args.plot, dpi=args.dpi)
        print(f"wrote {args.plot}")
    return 0


def _stdp_demo(args: argparse.Namespace) -> int:
    cfg = PatternConfig(duration=args.duration, seed=args.seed)
    res = run_pattern_demo(cfg)
    s = res.summary()
    print(
        f"pattern synapses {s['pattern_weight_before']:.3f} -> {s['pattern_weight_after']:.3f}, "
        f"background {s['background_weight_before']:.3f} -> {s['background_weight_after']:.3f}"
    )
    print(
        f"P(spike | pattern window): {s['hit_rate_before']:.2f} -> {s['hit_rate_after']:.2f}; "
        f"P(spike | noise window): {s['false_rate_before']:.2f} -> {s['false_rate_after']:.2f}"
    )
    serialization.save_pattern(args.out, res)
    print(f"wrote {args.out}")
    if args.plot:
        stdp_figure(res).savefig(args.plot, dpi=args.dpi)
        print(f"wrote {args.plot}")
    return 0


def _plot(args: argparse.Namespace) -> int:
    kind, res, extra = serialization.load(args.input)
    if kind == "neuron":
        traces = {lab: res.column(i) for i, lab in enumerate(extra["labels"])}
        fig = membrane_traces(traces, current=extra["current"])
    elif kind == "network":
        fig = network_figure(res)
    else:
        fig = stdp_figure(res)
    out = args.out or str(Path(args.input).with_suffix(".png"))
    fig.savefig(out, dpi=args.dpi)
    print(f"wrote {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spiking-neuron-sim",
        description="Spiking neuron models, an E/I network and STDP learning.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sim = sub.add_parser("simulate", help="simulate a neuron model or the E/I network")
    sim.add_argument("--model", choices=["lif", "izhikevich", "network"], default="izhikevich")
    sim.add_argument(
        "--preset",
        default="rs,fs,ib,ch",
        help=f"Izhikevich preset(s), comma separated (full names: {', '.join(PRESETS)})",
    )
    sim.add_argument("--current", type=float, default=10.0, help="step input amplitude")
    sim.add_argument("--delay", type=float, default=20.0, help="ms before the step starts")
    sim.add_argument("--duration", type=float, default=500.0, help="ms")
    sim.add_argument("--dt", type=float, default=0.0, help="step in ms (default: model specific)")
    sim.add_argument("--n-exc", type=int, default=800)
    sim.add_argument("--n-inh", type=int, default=200)
    sim.add_argument("--inhibition", type=float, default=1.0, help="inhibitory weight scale")
    sim.add_argument("--seed", type=int, default=0)
    sim.add_argument("--out", default="simulation.npz", help="result file")
    sim.add_argument("--plot", metavar="PNG", help="also render a figure to this file")
    sim.add_argument("--dpi", type=int, default=130)
    sim.set_defaults(func=_simulate)

    demo = sub.add_parser("stdp-demo", help="a neuron learns a repeating pattern with STDP")
    demo.add_argument("--duration", type=int, default=60_000, help="training time in ms")
    demo.add_argument("--seed", type=int, default=1)
    demo.add_argument("--out", default="stdp_demo.npz", help="result file")
    demo.add_argument("--plot", metavar="PNG", help="also render a figure to this file")
    demo.add_argument("--dpi", type=int, default=130)
    demo.set_defaults(func=_stdp_demo)

    plot = sub.add_parser("plot", help="render a figure from a saved result file")
    plot.add_argument("input", help=".npz written by simulate or stdp-demo")
    plot.add_argument("--out", help="output image (default: input name with .png)")
    plot.add_argument("--dpi", type=int, default=130)
    plot.set_defaults(func=_plot)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
