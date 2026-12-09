import numpy as np
import pytest
from matplotlib.figure import Figure

from spiking_neuron_sim import serialization
from spiking_neuron_sim.cli import main
from spiking_neuron_sim.izhikevich import simulate_izhikevich
from spiking_neuron_sim.network import SpikingNetwork
from spiking_neuron_sim.pattern import PatternConfig, run_pattern_demo
from spiking_neuron_sim.plotting import (
    membrane_traces,
    network_figure,
    raster_plot,
    stdp_figure,
)


def png_ok(path):
    return path.exists() and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_membrane_traces_one_axis_per_trace_plus_input():
    cur = np.full(400, 10.0)
    results = {n: simulate_izhikevich(cur, n) for n in ("rs", "fs")}
    fig = membrane_traces(results, current=cur)
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 3


def test_raster_plot_draws_every_spike():
    spikes = np.zeros((100, 6), dtype=bool)
    spikes[10, 0] = spikes[20, 5] = spikes[30, 2] = True
    fig = Figure()
    ax = fig.subplots()
    raster_plot(ax, spikes, dt=1.0, n_exc=4)
    drawn = sum(len(c.get_offsets()) for c in ax.collections)
    assert drawn == 3


def test_network_and_stdp_figures_build():
    net = SpikingNetwork(n_exc=40, n_inh=10, seed=1).run(100)
    assert len(network_figure(net).axes) == 2
    demo = run_pattern_demo(PatternConfig(duration=3_000))
    assert len(stdp_figure(demo).axes) == 4


def test_serialization_roundtrip_pattern(tmp_path):
    demo = run_pattern_demo(PatternConfig(duration=3_000, seed=5))
    path = tmp_path / "demo.npz"
    serialization.save_pattern(path, demo)
    kind, loaded, _ = serialization.load(path)
    assert kind == "stdp"
    assert np.array_equal(loaded.final_weights, demo.final_weights)
    assert loaded.config == demo.config
    assert loaded.rule == demo.rule
    assert loaded.false_rate_after == demo.false_rate_after


def test_cli_simulate_izhikevich_writes_files(tmp_path, capsys):
    out, png = tmp_path / "izh.npz", tmp_path / "izh.png"
    rc = main(
        [
            "simulate",
            "--preset",
            "rs,fs",
            "--duration",
            "300",
            "--out",
            str(out),
            "--plot",
            str(png),
        ]
    )
    assert rc == 0
    assert png_ok(png)
    text = capsys.readouterr().out
    assert "rs:" in text
    assert "fs:" in text
    kind, res, extra = serialization.load(out)
    assert kind == "neuron"
    assert extra["labels"] == ["rs", "fs"]
    assert res.spike_counts()[1] > res.spike_counts()[0]  # fast spiking fires more


def test_cli_simulate_lif_and_network(tmp_path):
    assert (
        main(["simulate", "--model", "lif", "--current", "3", "--out", str(tmp_path / "l.npz")])
        == 0
    )
    net = tmp_path / "n.npz"
    args = ["simulate", "--model", "network", "--n-exc", "40", "--n-inh", "10", "--duration", "100"]
    assert main([*args, "--out", str(net)]) == 0
    assert serialization.load(net)[0] == "network"


def test_cli_stdp_demo_then_plot(tmp_path, capsys):
    npz = tmp_path / "stdp.npz"
    assert main(["stdp-demo", "--duration", "3000", "--out", str(npz)]) == 0
    assert "P(spike | pattern window)" in capsys.readouterr().out
    fig = tmp_path / "fig.png"
    assert main(["plot", str(npz), "--out", str(fig)]) == 0
    assert png_ok(fig)


def test_cli_plot_defaults_output_next_to_input(tmp_path):
    npz = tmp_path / "net.npz"
    main(
        [
            "simulate",
            "--model",
            "network",
            "--n-exc",
            "30",
            "--n-inh",
            "8",
            "--duration",
            "80",
            "--out",
            str(npz),
        ]
    )
    assert main(["plot", str(npz)]) == 0
    assert png_ok(tmp_path / "net.png")


def test_cli_reports_errors_with_nonzero_exit(tmp_path, capsys):
    rc = main(["simulate", "--preset", "bogus", "--out", str(tmp_path / "x.npz")])
    assert rc == 2
    assert "unknown Izhikevich preset" in capsys.readouterr().err


def test_cli_requires_subcommand():
    with pytest.raises(SystemExit):
        main([])
