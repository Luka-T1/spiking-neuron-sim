# spiking-neuron-sim

Spiking neuron models, a small excitatory/inhibitory network and STDP learning in plain NumPy, with Matplotlib plots and a three-command CLI.

[![CI](https://github.com/Luka-T1/spiking-neuron-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/Luka-T1/spiking-neuron-sim/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

![Izhikevich firing regimes, an E/I network raster and an STDP weight-change plot](docs/assets/demo.png)

## Why this is interesting

Biological neurons communicate with discrete spikes, and *when* a spike arrives matters as much as how many arrive. This project is a compact, readable playground for that idea, small enough to read in one sitting and complete enough to reproduce textbook phenomena:

- **One equation, many cell types.** The Izhikevich neuron has two state variables and four parameters, yet reproduces the regular-spiking, fast-spiking, bursting and chattering patterns recorded from cortical cells. The LIF neuron is the minimal alternative with a closed-form firing rate to check against.
- **Excitation and inhibition together.** Cortex is a network of mostly excitatory pyramidal cells held in check by fast inhibitory interneurons. The 800 + 200 neuron network (the 4:1 ratio found in cortex) fires irregularly at a few Hz with population-wide rhythmic bursts; remove inhibition and the same network runs away.
- **Learning from spike timing.** In cultured hippocampal neurons, a synapse strengthens when the presynaptic spike precedes the postsynaptic one and weakens in the opposite order, within a window of tens of milliseconds (Bi & Poo, 1998). This pair-based STDP rule is implemented in its online, trace-based form, and a demo shows a single neuron discovering a spike pattern hidden in noise without any teacher signal.

## Quick start

From a clone of the repository (Python 3.10+):

```bash
pip install -e ".[dev]"                                                          # numpy, matplotlib, pytest, ruff
spiking-neuron-sim stdp-demo --plot stdp.png                                     # a neuron learns a hidden pattern
spiking-neuron-sim simulate --model izhikevich --preset rs,fs,ib,ch --plot regimes.png
```

The `plot` subcommand re-renders any saved result: `spiking-neuron-sim plot simulation.npz --out fig.png`. The library works without the CLI too:

```python
import numpy as np
from spiking_neuron_sim.izhikevich import simulate_izhikevich

current = np.r_[np.zeros(80), np.full(920, 10.0)]  # 250 ms at dt = 0.25 ms
res = simulate_izhikevich(current, "fast_spiking")
print(res.rates())  # firing rate in Hz
```

## How it works

1. **LIF** (`lif.py`): `tau_m dV/dt = -(V - V_rest) + R I`, integrated with forward Euler, spike and reset at threshold, plus an absolute refractory period. `lif_rate` gives the exact rate for a constant current, which the tests compare against.
2. **Izhikevich** (`izhikevich.py`): `dv/dt = 0.04 v^2 + 5 v + 140 - u + I`, `du/dt = a (b v - u)`, and on `v >= 30` the reset `v <- c`, `u <- u + d`. Seven presets from Izhikevich (2003) are named (`regular_spiking`, `fast_spiking`, `intrinsically_bursting`, `chattering`, `low_threshold_spiking`, `thalamo_cortical`, `resonator`) with short aliases such as `rs` and `fs`.
3. **Network** (`network.py`): 800 excitatory regular-spiking cells with heterogeneous parameters and 200 inhibitory fast-spiking cells, random all-to-all weights (inhibitory synapses are stronger than excitatory ones), and independent Gaussian thalamic noise as the only external drive. `SpikingNetwork.run` returns the spike raster and population rate; `inhibition=0` switches inhibition off.
4. **STDP** (`stdp.py`): `dw = A+ exp(-dt/tau+)` for `dt = t_post - t_pre > 0` and `dw = -A- exp(dt/tau-)` for `dt < 0`, with hard bounds `[0, w_max]`. The online version keeps exponentially decaying pre- and postsynaptic traces, so each spike triggers an update in O(synapses) and matches the window exactly for isolated pairs.
5. **Pattern demo** (`pattern.py`): 50 afferents fire 8 Hz Poisson noise; 15 of them also emit a frozen 4 ms volley at the start of half of the 100 ms windows. All afferents have the same mean rate, so only spike timing identifies the pattern. A LIF neuron with exponential synaptic currents starts with weak random weights and learns online with `A- / A+ = 1.7`; selectivity is then measured with frozen weights on fresh input.
6. **Plots and CLI** (`plotting.py`, `cli.py`): figures are built with `matplotlib.figure.Figure` (no GUI backend needed), results are stored as `.npz` so `plot` can render them later. The figures in `docs/assets` come from `scripts/make_figures.py`, and the test suite (`pytest`, 40+ tests) covers firing-rate monotonicity, the LIF closed form, Izhikevich spike-count regimes, the STDP sign and window, learning outcomes and the CLI.

## Results

All numbers come from the fixed seeds in `scripts/make_figures.py` and run in about a minute on a laptop CPU.

| Experiment | Setup | Result |
| --- | --- | --- |
| LIF f-I curve | `I = 2, 3, 4, 6 nA`, `dt = 0.1 ms` | 33.5, 62.5, 87.5, 128 Hz vs. 33.6, 63.0, 87.7, 129 Hz analytical |
| Izhikevich regimes | `I = 10`, 1 s | regular spiking 23, intrinsically bursting 33, chattering 75, fast spiking 111 spikes |
| E/I network | 800 E + 200 I, 1 s | E 7.7 Hz, I 7.3 Hz; without inhibition E 92.0 Hz |
| STDP pattern learning | 60 s of training | background weights 0.122 to 0.015 (mean); 7 of 15 pattern synapses saturate at `w_max`; P(output spike in a noise-only window) falls from 0.83 to 0.01 while P(spike in a pattern window) stays at 1.00 |

The pattern neuron starts out firing on nearly every window, noise or pattern, and ends up silent on noise and still reliable on the pattern. Not all pattern synapses are kept: the neuron only needs part of the volley to detect it, so the remaining pattern synapses decay with the background.

![STDP learning: window, weight trajectories, per-synapse change and selectivity](docs/assets/stdp_learning.png)

![Izhikevich regimes under the same step input](docs/assets/izhikevich_regimes.png)

![Raster of the E/I network](docs/assets/network_raster.png)

## References

- E. M. Izhikevich, "Simple model of spiking neurons", *IEEE Transactions on Neural Networks* 14(6), 1569-1572, 2003.
- G. Bi, M. Poo, "Synaptic modifications in cultured hippocampal neurons: dependence on spike timing, synaptic strength, and postsynaptic cell type", *Journal of Neuroscience* 18(24), 10464-10472, 1998.
- S. Song, K. D. Miller, L. F. Abbott, "Competitive Hebbian learning through spike-timing-dependent synaptic plasticity", *Nature Neuroscience* 3, 919-926, 2000.
- T. Masquelier, R. Guyonneau, S. J. Thorpe, "Spike timing dependent plasticity finds the start of repeating patterns in continuous spike trains", *PLoS ONE* 3(1), e1377, 2008.
- W. Gerstner, W. Kistler, *Spiking Neuron Models*, Cambridge University Press, 2002.
- L. Lapicque, "Recherches quantitatives sur l'excitation electrique des nerfs traitee comme une polarisation", *J. Physiol. Pathol. Gen.* 9, 620-635, 1907 (the integrate-and-fire model).

## Roadmap / Releases

- **v0.1.0 (current):** LIF and Izhikevich neurons with seven presets, 800 + 200 E/I network, pair-based STDP, repeating-pattern demo, raster/membrane/weight-change plots, `simulate`, `stdp-demo` and `plot` CLI.
- **v0.2.0:** `spiking-neuron-sim fi-curve` subcommand that sweeps the input current and plots the f-I curves of LIF and of each Izhikevich preset side by side, with the analytical LIF curve overlaid and a test for the rheobase of every preset.
- **v0.3.0:** Triplet STDP (Pfister & Gerstner, 2006) as a second rule behind `stdp-demo --rule {pair,triplet}`, with a test that the triplet rule's weight change depends on the postsynaptic firing rate while the pair rule's does not.
- **v0.4.0:** Plastic excitatory-to-excitatory synapses inside `SpikingNetwork` (STDP plus weight normalisation) behind `simulate --model network --stdp`, with a plot of the weight distribution before and after one minute of simulated activity.

## License

[MIT](LICENSE) (c) Luka Tomašević
