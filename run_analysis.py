"""
Runs every simulation and makes the figures.

    python run_analysis.py

Takes about a minute. Output: figures/ and results/.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

import axon as A

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})
GREY, BLUE, ORANGE, RED = "#4a5568", "#2b6cb0", "#dd6b20", "#c53030"

# --- the two reference axons ---
print("Healthy myelinated and unmyelinated axons...")
unmy = A.build_axon("unmyelinated")
t_u, V_u = A.simulate(unmy, t_max=16)
my = A.build_axon("myelinated", 0.0)
t_m, V_m = A.simulate(my, t_max=16)
cv_u = A.conduction_velocity(t_u, V_u, unmy)
cv_m = A.conduction_velocity(t_m, V_m, my)
length_mm = my["x_um"][-1] / 1000


# ---------------------------------------------------------------------------
# Figure 1: the spike travelling along each axon (space-time picture)
# ---------------------------------------------------------------------------
print("Figure 1...")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for ax, (t, V, axn, name, cv) in zip(axes, [
        (t_u, V_u, unmy, "Unmyelinated", cv_u),
        (t_m, V_m, my, "Myelinated", cv_m)]):
    im = ax.pcolormesh(t, axn["x_um"] / 1000, V.T, cmap="magma", vmin=-80, vmax=40,
                       shading="auto", rasterized=True)
    ax.set_title(f"{name}: {cv:.2f} m/s", loc="left")
    ax.set_xlabel("Time (ms)")
axes[0].set_ylabel("Position along axon (mm)")
cb = fig.colorbar(im, ax=axes, shrink=0.9)
cb.set_label("Membrane potential (mV)")
fig.suptitle("Each bright band is one action potential travelling along the axon. "
             "Steeper band = faster.", x=0.02, ha="left", fontsize=10, y=1.03)
fig.savefig("figures/fig1_spike_travelling.png")
plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: saltatory conduction, a snapshot of voltage and Na+ current
# ---------------------------------------------------------------------------
print("Figure 2...")
def arrival_everywhere(t, V, threshold=-30.0):
    """First time each piece of axon rises above the threshold (NaN if never)."""
    above = V >= threshold
    out = t[np.argmax(above, axis=0)].astype(float)
    out[~above.any(axis=0)] = np.nan
    return out

fig, axes = plt.subplots(2, 2, figsize=(9, 5), sharex=True)
for col, (axn, name, color, t_end) in enumerate(((unmy, "Unmyelinated", GREY, 12.0),
                                                  (my, "Myelinated", BLUE, 3.0))):
    t, V, ina = A.simulate(axn, t_max=t_end, sample_every=0.005, record_ina=True)
    # Take the snapshot when the spike front reaches node 15 (3 mm, mid-axon).
    node15 = np.flatnonzero(axn["is_node"])[15]
    k = np.argmax(V[:, node15] >= -30)
    x_mm = axn["x_um"] / 1000
    show = x_mm <= 6.1
    # Na+ current per um of axon (nA/um), so short nodes and long pieces compare fairly:
    # density (uA/cm^2) * circumference (cm) -> uA/cm, then * 1e-4 cm/um * 1e3 nA/uA.
    ina_per_um = -ina[k] * np.pi * A.DIAMETER * 0.1     # inward shown as positive

    ax = axes[0, col]
    ax.plot(x_mm[show], V[k, show], color=color, lw=2)
    ax.set_title(f"{name}, t = {t[k]:.2f} ms", loc="left")
    ax.set_ylim(-85, 50)
    if col == 0:
        ax.set_ylabel("Voltage (mV)")

    ax = axes[1, col]
    if axn is my:
        nd = axn["is_node"]
        ax.vlines(x_mm[nd], 0, ina_per_um[nd], color=color, lw=2)
        ax.scatter(x_mm[nd], ina_per_um[nd], color=color, s=14, zorder=3)
        ax.axhline(0, color=GREY, lw=0.6)
    else:
        ax.fill_between(x_mm[show], 0, ina_per_um[show], color=color, step="mid", lw=0)
    if col == 0:
        ax.set_ylabel("Na$^+$ current flowing in\n(nA per µm of axon)")
    ax.set_xlabel("Position along axon (mm)")
axes[1, 0].text(0.98, 0.95, "Na$^+$ enters all along\nthe membrane", transform=axes[1, 0].transAxes,
                va="top", ha="right", fontsize=8.5, color=GREY)
axes[1, 1].text(0.98, 0.95, "Na$^+$ enters only at the nodes (dots);\nthe myelinated stretches in between\njust carry the current passively",
                transform=axes[1, 1].transAxes, va="top", ha="right", fontsize=8.5, color=BLUE)
fig.suptitle("Saltatory conduction: the spike regenerates only at nodes of Ranvier and 'jumps' between them",
             x=0.02, ha="left", fontsize=10, y=1.02)
fig.tight_layout()
fig.savefig("figures/fig2_saltatory_conduction.png")
plt.close(fig)


# ---------------------------------------------------------------------------
# Demyelination sweep
# ---------------------------------------------------------------------------
print("Demyelination sweep (the slow part)...")
levels = np.round(np.arange(0.0, 0.801, 0.025), 3)
cvs, peaks, traces = [], [], {}
for lvl in levels:
    axn = A.build_axon("myelinated", lvl)
    t, V = A.simulate(axn, t_max=40)
    cvs.append(A.conduction_velocity(t, V, axn))
    node25 = np.flatnonzero(axn["is_node"])[25]
    peaks.append(V[:, node25].max())
    if lvl in (0.0, 0.3, 0.5):
        traces[lvl] = (t, V, axn)
    print(f"  {lvl:.3f}: {cvs[-1]:.3f} m/s, peak at node 25 = {peaks[-1]:.1f} mV")
cvs, peaks = np.array(cvs), np.array(peaks)
blocked = np.isnan(cvs)
block_at = levels[blocked][0] if blocked.any() else np.nan

np.savetxt("results/demyelination_sweep.csv",
           np.column_stack([levels, cvs, peaks]), delimiter=",", fmt="%.3f",
           header="myelin_lost_fraction,conduction_velocity_m_per_s,peak_V_node25_mV",
           comments="")


# ---------------------------------------------------------------------------
# Figure 3: speed against myelin loss
# ---------------------------------------------------------------------------
print("Figure 3...")
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(levels * 100, cvs, color=BLUE, lw=2, marker="o", ms=3.5, label="Myelinated axon")
ax.axhline(cv_u, color=GREY, ls=":", label=f"Unmyelinated ({cv_u:.2f} m/s)")
if blocked.any():
    ax.axvspan(block_at * 100 - 1.25, levels[-1] * 100 + 1.25, color=RED, alpha=0.12, lw=0)
    ax.text(block_at * 100 + 1, cv_m * 0.9, "conduction\nblock:\nspike never\narrives",
            color=RED, fontsize=8.5, va="top")
ax.set_xlabel("Myelin lost along every internode (%)")
ax.set_ylabel("Conduction velocity (m/s)")
ax.set_ylim(0, cv_m * 1.1)
ax.legend(frameon=False, loc="upper center")
ax.set_title("Losing myelin slows the signal, then stops it", loc="left", fontsize=10)
fig.savefig("figures/fig3_velocity_vs_demyelination.png")
plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: what a neuron "downstream" sees
# ---------------------------------------------------------------------------
print("Figure 4...")
fig, axes = plt.subplots(3, 1, figsize=(6.5, 6), sharex=True, sharey=True)
show_nodes = [5, 15, 25]
shades = ["#90cdf4", BLUE, "#1a365d"]
for ax, lvl in zip(axes, (0.0, 0.3, 0.5)):
    t, V, axn = traces[lvl]
    node_idx = np.flatnonzero(axn["is_node"])
    for j, nd in enumerate(show_nodes):
        ax.plot(t, V[:, node_idx[nd]], color=shades[j], lw=1.3,
                label=f"node {nd} ({axn['x_um'][node_idx[nd]] / 1000:.1f} mm)")
    cv = cvs[levels == lvl][0]
    status = "blocked" if np.isnan(cv) else f"{cv:.2f} m/s"
    ax.set_title(f"{lvl * 100:.0f}% myelin lost: {status}", loc="left", fontsize=9.5)
    ax.set_ylabel("V (mV)")
    ax.set_xlim(0, 25)
axes[0].legend(frameon=False, fontsize=8, loc="upper right")
axes[-1].set_xlabel("Time (ms)")
fig.suptitle("The same spike recorded at three points along the axon", x=0.02,
             ha="left", fontsize=10)
fig.tight_layout()
fig.savefig("figures/fig4_recordings_at_nodes.png")
plt.close(fig)


# ---------------------------------------------------------------------------
summary = [
    f"Axon length: {length_mm:.1f} mm, diameter 2 um, {A.N_NODES} nodes, 200 um internodes",
    f"Unmyelinated velocity: {cv_u:.2f} m/s",
    f"Healthy myelinated velocity: {cv_m:.2f} m/s ({cv_m / cv_u:.1f}x faster)",
    f"Velocity at 10% myelin loss: {cvs[levels == 0.1][0]:.2f} m/s",
    f"Velocity at 30% myelin loss: {cvs[levels == 0.3][0]:.2f} m/s",
    f"Conduction block from: {block_at * 100:.1f}% myelin loss",
]
open("results/summary.txt", "w").write("\n".join(summary) + "\n")
print("\n".join(summary))
