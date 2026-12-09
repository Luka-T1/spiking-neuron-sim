# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-09

### Added

- Leaky integrate-and-fire neuron with refractory period and an analytical firing rate.
- Izhikevich neuron with seven named presets (regular spiking, fast spiking, intrinsically
  bursting, chattering, low-threshold spiking, thalamo-cortical, resonator).
- Excitatory/inhibitory network of 800 + 200 Izhikevich neurons with population-rate readout.
- Pair-based STDP rule with an online trace implementation and hard weight bounds.
- Repeating-pattern learning demo in which one neuron becomes selective for a hidden pattern.
- Raster, membrane-trace, network and STDP weight-change plots.
- `spiking-neuron-sim` CLI with `simulate`, `stdp-demo` and `plot` subcommands and `.npz` result files.
- Test suite, ruff configuration and GitHub Actions CI for Python 3.10, 3.11 and 3.12.

[0.1.0]: https://github.com/Luka-T1/spiking-neuron-sim/releases/tag/v0.1.0
