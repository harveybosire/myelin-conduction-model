"""
A model axon built from many small pieces ("compartments").

Each compartment is a short cylinder of membrane. Neighbouring compartments are
connected by the inside of the axon (the axoplasm), which lets current flow
from one piece to the next. That flow is what carries the action potential
along the axon.

Three kinds of axon can be built:
  - unmyelinated : every compartment has Hodgkin-Huxley Na+ and K+ channels
  - myelinated   : channels only at the nodes of Ranvier; the stretches in
                   between (internodes) are wrapped in myelin, which lowers
                   their capacitance and leak a lot
  - demyelinated : like myelinated, but the internode myelin is partly or
                   fully lost (capacitance and leak go back up), while the
                   internode still has no Na+ channels, as in multiple sclerosis

Units: mV, ms, uA/cm^2, mS/cm^2, uF/cm^2, cm.
"""

import numpy as np
from scipy.linalg import solve_banded

# ---------------- Membrane parameters (Hodgkin & Huxley 1952) ----------------
C_M = 1.0       # bare membrane capacitance, uF/cm^2
G_NA = 120.0    # mS/cm^2
G_K = 36.0      # mS/cm^2
G_L = 0.3       # leak, mS/cm^2
E_NA, E_K, E_L = 50.0, -77.0, -54.387  # reversal potentials, mV
V_REST = -65.0

# ---------------- Geometry ----------------
DIAMETER = 2e-4      # 2 um, in cm
R_AXIAL = 0.1        # axoplasm resistivity, kOhm*cm (= 100 Ohm*cm)
NODE_LENGTH = 1e-4   # node of Ranvier: 1 um long, in cm
DX = 10e-4           # internode pieces are 10 um long, in cm
INTERNODE_COMPS = 20 # pieces per internode -> 200 um internodes
N_NODES = 31         # nodes of Ranvier

# Nodes of Ranvier pack ion channels much more densely than ordinary
# membrane. Here node channel density = 10x the HH squid-axon value.
NODE_DENSITY = 10.0

# Myelin reduces capacitance and leak by this factor (roughly one over the
# number of wraps; real myelin has tens of wraps).
MYELIN_FACTOR = 0.02



# ---------------- HH gate rate functions ----------------
def _safe(x):
    return np.where(np.abs(x) < 1e-7, 1e-7, x)

def alpha_m(v): x = _safe(v + 40); return 0.1 * x / (1 - np.exp(-x / 10))
def beta_m(v):  return 4.0 * np.exp(-(v + 65) / 18)
def alpha_h(v): return 0.07 * np.exp(-(v + 65) / 20)
def beta_h(v):  return 1.0 / (1 + np.exp(-(v + 35) / 10))
def alpha_n(v): x = _safe(v + 55); return 0.01 * x / (1 - np.exp(-x / 10))
def beta_n(v):  return 0.125 * np.exp(-(v + 65) / 80)


def build_axon(kind="myelinated", demyelination=0.0):
    """Return per-compartment properties for one axon.

    demyelination: 0 = healthy myelin, 1 = myelin completely gone
    (only used for kind="myelinated").
    """
    n_comp = (N_NODES - 1) * (INTERNODE_COMPS + 1) + 1
    is_node = np.zeros(n_comp, dtype=bool)
    is_node[:: INTERNODE_COMPS + 1] = True
    length = np.where(is_node, NODE_LENGTH, DX)          # cm
    # position of the centre of each piece, in um
    position_um = (np.cumsum(length) - length / 2) * 1e4

    if kind == "unmyelinated":
        has_channels = np.ones(n_comp, dtype=bool)
        density = np.ones(n_comp)
        cap = np.full(n_comp, C_M)
        leak = np.full(n_comp, G_L)
    elif kind == "myelinated":
        has_channels = is_node.copy()
        density = np.where(is_node, NODE_DENSITY, 0.0)
        # Internode value slides from "myelinated" (factor 0.02) to "bare" (1).
        f = MYELIN_FACTOR + demyelination * (1 - MYELIN_FACTOR)
        cap = np.where(is_node, C_M, C_M * f)
        leak = np.where(is_node, G_L, G_L * f)
    else:
        raise ValueError(kind)

    return dict(n=n_comp, x_um=position_um, is_node=is_node, length=length,
                has_channels=has_channels, density=density, cap=cap, leak=leak)


def coupling(length):
    """Axial conductance between neighbouring pieces, per cm^2 of membrane.

    The axoplasm between the centres of pieces i and i+1 is a resistor:
        R = 4 * Ra * (L_i + L_i+1)/2 / (pi * d^2)
    Dividing 1/R by the membrane area of piece i (pi * d * L_i) gives
        g = d / (2 * Ra * L_i * (L_i + L_i+1))        in mS/cm^2
    Short pieces (nodes) feel their neighbours strongly.
    Returns (g_to_right, g_to_left) for every piece.
    """
    pair = length[:-1] + length[1:]
    g_right = np.r_[DIAMETER / (2 * R_AXIAL * length[:-1] * pair), 0.0]
    g_left = np.r_[0.0, DIAMETER / (2 * R_AXIAL * length[1:] * pair)]
    return g_right, g_left


def simulate(axon, t_max=40.0, dt=0.005, stim_nA=2.0, stim_dur=0.5, sample_every=0.02,
             record_ina=False):
    """Stimulate the first compartment and let the spike travel.

    The voltage is updated with a semi-implicit (backward Euler) step, which
    stays stable even though myelinated pieces have a tiny capacitance.
    Gates use the exponential Euler update.

    Returns t (ms), V (time x compartment, mV) sampled every `sample_every` ms.
    With record_ina=True it also returns the Na+ current density (uA/cm^2,
    negative = flowing into the cell) at the same sample times.
    """
    n = axon["n"]
    ch = axon["density"]   # channel density multiplier (0 = no channels)
    cap, leak = axon["cap"], axon["leak"]

    v = np.full(n, V_REST)
    m = alpha_m(v) / (alpha_m(v) + beta_m(v))
    h = alpha_h(v) / (alpha_h(v) + beta_h(v))
    k = alpha_n(v) / (alpha_n(v) + beta_n(v))

    # The leak reversal is chosen so that every compartment rests at -65 mV,
    # whether or not it has channels.
    g_na0 = ch * G_NA * m**3 * h
    g_k0 = ch * G_K * k**4
    e_leak = V_REST + (g_na0 * (V_REST - E_NA) + g_k0 * (V_REST - E_K)) / leak

    steps = int(round(t_max / dt))
    every = max(1, int(round(sample_every / dt)))
    t_out, v_out, ina_out = [], [], []
    g_na = ch * G_NA * m**3 * h

    # Coupling to the neighbours on each side (zero at the sealed ends).
    g_right, g_left = coupling(axon["length"])
    # Banded matrix layout for solve_banded: [upper diagonal, diagonal, lower diagonal]
    upper = np.r_[0.0, -g_right[:-1]]
    lower = np.r_[-g_left[1:], 0.0]

    # Stimulus: a total current (nA) into the first piece, turned into a density.
    area0 = np.pi * DIAMETER * axon["length"][0]          # cm^2
    stim_density = stim_nA * 1e-3 / area0                 # uA/cm^2

    for step in range(steps + 1):
        t = step * dt
        if step % every == 0:
            t_out.append(t)
            v_out.append(v.copy())
            if record_ina:
                ina_out.append(g_na * (v - E_NA))

        # 1) update gates (exponential Euler)
        for gate, a_f, b_f in ((0, alpha_m, beta_m), (1, alpha_h, beta_h), (2, alpha_n, beta_n)):
            a, b = a_f(v), b_f(v)
            tau, inf = 1 / (a + b), a / (a + b)
            if gate == 0: m = inf + (m - inf) * np.exp(-dt / tau)
            elif gate == 1: h = inf + (h - inf) * np.exp(-dt / tau)
            else: k = inf + (k - inf) * np.exp(-dt / tau)

        # 2) channel conductances with the new gate values
        g_na = ch * G_NA * m**3 * h
        g_k = ch * G_K * k**4
        g_tot = g_na + g_k + leak
        drive = g_na * E_NA + g_k * E_K + leak * e_leak

        i_stim = np.zeros(n)
        if t < stim_dur:
            i_stim[0] = stim_density

        # 3) solve for the new voltages:
        # (C/dt + g_tot + axial) * V_new - axial * neighbours = C/dt * V + drive + I
        diag = cap / dt + g_tot + g_right + g_left
        ab = np.vstack([upper, diag, lower])
        rhs = cap / dt * v + drive + i_stim
        v = solve_banded((1, 1), ab, rhs)

    if record_ina:
        return np.array(t_out), np.array(v_out), np.array(ina_out)
    return np.array(t_out), np.array(v_out)


def arrival_times(t, V, axon, threshold=-30.0):
    """Time (ms) at which each node first rises above the threshold (NaN if never).

    -30 mV is 35 mV above rest: clearly a spike, not just passive spread.
    """
    nodes = np.flatnonzero(axon["is_node"])
    times = np.full(nodes.size, np.nan)
    for i, c in enumerate(nodes):
        above = np.flatnonzero(V[:, c] >= threshold)
        if above.size:
            times[i] = t[above[0]]
    return nodes, times


def conduction_velocity(t, V, axon, first_node=5, last_node=25):
    """Speed (m/s) between two nodes, away from the stimulated end.

    Returns NaN if the spike never reaches the last node (conduction block).
    """
    nodes, times = arrival_times(t, V, axon)
    t1, t2 = times[first_node], times[last_node]
    if np.isnan(t1) or np.isnan(t2):
        return np.nan
    distance_m = (axon["x_um"][nodes[last_node]] - axon["x_um"][nodes[first_node]]) * 1e-6
    return distance_m / ((t2 - t1) * 1e-3)
