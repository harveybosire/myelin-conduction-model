# Myelin, saltatory conduction and demyelination

A compartmental Hodgkin–Huxley model of an axon, written in Python, to study how myelin speeds up action potential conduction and what happens when myelin is lost, as in multiple sclerosis.

![Conduction velocity against myelin loss](figures/fig3_velocity_vs_demyelination.png)

## Key findings

- **Myelin speeds conduction about 7×:** 3.30 m/s, against 0.47 m/s for the same 2 µm axon without myelin.
- **Na⁺ enters only at the nodes of Ranvier in the myelinated axon.** The internodes carry the signal passively, so the spike regenerates node to node (saltatory conduction).
- **Demyelination slows conduction steeply.** At 10% myelin loss the speed is 1.10 m/s, and at 30% loss it is 0.51 m/s.
- **Above about 60% myelin loss the spike fails to propagate (conduction block).** The demyelinated internodes become leaky, but they have no Na⁺ channels to regenerate the spike.

## Model

The axon is 6 mm long, with 31 nodes of Ranvier spaced 200 µm apart, divided into 631 compartments coupled through the axoplasm (the cable equation).

| | Unmyelinated | Myelinated | Demyelinated |
|---|---|---|---|
| Na⁺/K⁺ channels (Hodgkin–Huxley) | everywhere | nodes only (10× density) | nodes only |
| Internode capacitance and leak | bare membrane | 2% of bare | rising back towards bare |

- **Integration:** the voltage is updated with a semi-implicit (backward Euler) step, solved as a tridiagonal system with `scipy.linalg.solve_banded`. This stays stable despite the very small capacitance of the myelinated compartments. The gates use exponential Euler.
- **Measurements:** I stimulate one end and record when each node first crosses −30 mV. Conduction velocity is measured between nodes 5 and 25, to avoid effects at the two ends.
- **Numerical check:** halving the time step (from 0.005 to 0.0025 ms) changes the velocities by less than 0.5%.

## Figures

**Fig. 1** shows the spike travelling along each axon; a steeper band means faster conduction.

![](figures/fig1_spike_travelling.png)

**Fig. 2** is a snapshot of voltage and Na⁺ current along the axon. In the myelinated axon, Na⁺ enters only at the nodes.

![](figures/fig2_saltatory_conduction.png)

**Fig. 4** shows the same spike recorded at 1, 3 and 5 mm as myelin is lost. The spikes arrive later and get smaller.

![](figures/fig4_recordings_at_nodes.png)

## Limitations

- **Squid-axon kinetics.** The model uses Hodgkin–Huxley kinetics from squid axon at 6.3 °C, so absolute speeds are lower than in mammalian axons (about 10 m/s for a 2 µm myelinated fibre). The ratios and trends are the meaningful results.
- **Uniform myelin loss.** Demyelination is applied evenly along the axon; real MS lesions are focal and patchy.
- **Simplified myelin.** Myelin is represented only as lower capacitance and leak. Paranodes, the periaxonal space and juxtaparanodal K⁺ channels are not modelled.

## Next steps

- Focal lesions: demyelinate only a few internodes.
- Remyelination with thinner myelin.
- Na⁺ channel redistribution along demyelinated internodes.
- Diameter scaling of conduction velocity.

## Running it

```bash
pip install -r requirements.txt
python run_analysis.py
```

This takes about a minute and writes the figures to `figures/` and the data tables to `results/`.

| File | Contents |
|---|---|
| `axon.py` | the model: axon geometry, channels, simulation, velocity measurement |
| `run_analysis.py` | all simulations and figures |
| `results/` | CSV data and summary numbers |

## References

- Hodgkin AL, Huxley AF (1952). A quantitative description of membrane current and its application to conduction and excitation in nerve. *J Physiol* 117:500–544. https://physoc.onlinelibrary.wiley.com/doi/10.1113/jphysiol.1952.sp004764
- Waxman SG (2006). Axonal conduction and injury in multiple sclerosis: the role of sodium channels. *Nat Rev Neurosci* 7:932–941. https://www.nature.com/articles/nrn2023
- Dayan P, Abbott LF (2001). *Theoretical Neuroscience*, chapter 6. MIT Press.

---
Harvey Bosire, BSc Biomedical Sciences, Maastricht University
