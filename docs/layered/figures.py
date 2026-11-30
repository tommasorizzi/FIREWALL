"""Build the vector figures for the W/EUROFER heat-solver report from CTest's CSVs."""

from pathlib import Path
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

base = Path(sys.argv[1]).resolve()
dest = base / "layered-report"
dest.mkdir(exist_ok=True)
W, E, INK, GOLD, FADE = "#246484", "#bc6140", "#182e38", "#d49b32", "#a6b4b8"
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 10,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": INK,
        "axes.edgecolor": FADE,
        "legend.frameon": False,
        "lines.linewidth": 1.7,
        "pdf.fonttype": 42,
    }
)


def save(fig, name):
    fig.savefig(dest / (name + ".pdf"), bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def data(case):
    return np.genfromtxt(base / f"layered_{case}.csv", names=True, delimiter=",")


def bond(ax, x=0.5):
    ax.axvline(x, color=FADE, ls=":", lw=1.3, zorder=0)


fig, a = plt.subplots(figsize=(8, 2.7))
a.set(xlim=(0, 10), ylim=(0, 3.1))
a.axis("off")
for i, d in enumerate([1.5, 2.65, 2.1]):
    y = 2.15 - i * 0.72
    a.add_patch(Rectangle((2, y), d, 0.49, fc="#bad8e5"))
    a.add_patch(Rectangle((2 + d, y), 5.9 - d, 0.49, fc="#f0cabc"))
    a.plot([2 + d] * 2, [y, y + 0.49], c=INK, lw=1.4)
    a.scatter(np.linspace(2, 7.9, 15), np.full(15, y + 0.245), s=9, c=INK)
    a.text(1.8, y + 0.245, f"Triangle {i + 1}", ha="right", va="center")
a.text(2, 2.88, "Plasma-facing surface", ha="left", c=W)
a.text(7.9, 2.88, "Insulated back face", ha="right", c=E)
a.text(8.17, 2.41, "Tungsten", color=W, va="center", weight="bold")
a.text(8.17, 1.69, "EUROFER97", color=E, va="center", weight="bold")
a.annotate("", xy=(7.9, 0.3), xytext=(2, 0.3), arrowprops=dict(arrowstyle="->", color=INK))
a.text(4.95, 0.03, "Depth into wall, s", ha="center")
save(fig, "columns")

fig, a = plt.subplots(figsize=(8, 2.25))
a.set(xlim=(-0.15, 1.15), ylim=(0, 1))
a.axis("off")
a.add_patch(Rectangle((0, 0.36), 0.31, 0.27, color="#bad8e5"))
a.add_patch(Rectangle((0.31, 0.36), 0.69, 0.27, color="#f0cabc"))
a.plot([0.31] * 2, [0.28, 0.78], c=INK, lw=1.6)
a.scatter([0, 1], [0.49, 0.49], s=60, color=[W, E], zorder=3)
a.text(0, 0.72, "W point $T_i$", ha="center", color=W)
a.text(0.31, 0.86, "Physical bond $T_I$", ha="center", weight="bold")
a.text(1, 0.72, "EUROFER point $T_{i+1}$", ha="center", color=E)
for x0, x1, lab in [(0, 0.31, r"$\ell_W$"), (0.31, 1, r"$\ell_E$")]:
    a.annotate("", xy=(x1, 0.21), xytext=(x0, 0.21), arrowprops=dict(arrowstyle="<->", color=INK))
    a.text((x0 + x1) / 2, 0.06, lab, ha="center")
a.text(0.15, 0.495, r"$k_W(T_i)$", ha="center", va="center")
a.text(0.68, 0.495, r"$k_E(T_{i+1})$", ha="center", va="center")
save(fig, "bond")

a1 = data("steady")
r = a1[a1["bond_m"] == 0.002]
fig, axes = plt.subplots(1, 2, figsize=(8, 2.65), width_ratios=[1.35, 1], layout="constrained")
for a, xmax in zip(axes, [18.4, 3.1]):
    x = np.sort(np.r_[r["depth_m"], 0.002])
    y = 629 - 1.0e5 * (np.minimum(x, 0.002) / 150 + np.maximum(x - 0.002, 0) / 30)
    a.axvspan(0, 2, color="#e5f0f5")
    a.axvspan(2, xmax, color="#faeee9")
    a.plot(x * 1000, y, color=INK, label="Exact profile")
    a.plot(r["depth_m"] * 1000, r["computed_K"], "o", mec=W, mfc="white", ms=5, label="FIREWALL")
    a.plot(2, r["T_bond_K"][0], "D", ms=5, color=E, label="Recovered bond")
    a.set(xlim=(0, xmax), xlabel="Depth (mm)", ylabel="Temperature (K)")
axes[1].set(ylim=(623.8, 629.4), title="First 3.1 mm")
axes[0].legend(fontsize=8)
save(fig, "steady")

b = data("conservation")
fig, axes = plt.subplots(1, 3, figsize=(8, 2.38), sharey=True, layout="constrained")
for k, a in enumerate(axes):
    r = b[b["case"] == k]
    t = r["time_s"] * 1.0e3
    a.axvspan(0, 0.2, color="#eef1ef")
    for field, label, color, ls in [
        ("applied_J_m2", "Applied", INK, "--"),
        ("stored_W_J_m2", "Stored in W", W, "-"),
        ("stored_E_J_m2", "Stored in EUROFER", E, "-"),
    ]:
        a.plot(t, r[field] * 1e-3, ls=ls, c=color, label=label)
    a.set(
        xlim=(0, 0.8),
        ylim=(0, 65),
        xlabel="Time (ms)",
        title=["W source", "EUROFER source", "Source across bond"][k],
    )
axes[0].set_ylabel("Energy (kJ/m²)")
axes[1].legend(loc="lower center", fontsize=7)
save(fig, "conservation")

c = data("memento")
fig, (p, q) = plt.subplots(1, 2, figsize=(8, 2.65), layout="constrained", width_ratios=[1, 1.5])
d, S = np.loadtxt(Path(__file__).resolve().parents[2] / "tests/layered/source.tsv", unpack=True)
p.fill_between(d * 1000, 0, S / 1e9, color="#dce9ed")
p.plot(d * 1000, S / 1e9, c=W)
bond(p)
p.set(xlim=(0, 1.15), xlabel="Depth (mm)", ylabel="Power density (GW/m³)", title="Common volumetric source")
for time, m, col in [(1e-4, "o", W), (4e-4, "s", E)]:
    r = c[(c["dy_um"] == 16) & (c["grid"] == 0) & np.isclose(c["time_s"], time)]
    x = r["depth_m"] * 1e3
    q.plot(x, r["firewall_K"], c=col, label=f"FIREWALL  {time * 1e6:.0f} µs")
    q.plot(
        x[::4], r["memento_K"][::4], m, ms=3, mfc="white", mec=col, label=f"MEMENTO   {time * 1e6:.0f} µs"
    )
bond(q)
q.set(xlim=(0, 1.3), xlabel="Depth (mm)", ylabel="Temperature (K)", title="Native grids, 16 µm spacing")
q.legend(fontsize=7, loc="upper right")
save(fig, "profiles")

fig, (a, bx) = plt.subplots(1, 2, figsize=(8, 2.65), layout="constrained")
for grid, lab, col in [(0, "FIREWALL native grid", W), (1, "FIREWALL matched centres", E)]:
    g = c[(c["grid"] == grid) & (c["dy_um"] == 16)]
    r = g[np.isclose(g["time_s"], 4e-4)]
    a.plot(r["depth_m"] * 1e3, r["firewall_K"] - r["memento_K"], c=col, label=lab)
    _, idx = np.unique(g["time_s"], return_index=True)
    bx.plot(g["time_s"][idx] * 1e6, g["fw_bond_flux_W_m2"][idx] / 1e6, "o-", ms=4, c=col, label=lab)
bx.plot(
    g["time_s"][idx] * 1e6,
    g["me_bond_flux_W_m2"][idx] / 1e6,
    "x--",
    c=INK,
    label="MEMENTO reconstructed",
    ms=6,
)
bond(a)
a.axhline(0, c=FADE, lw=0.6)
a.set(
    xlim=(0, 1.05),
    xlabel="Depth (mm)",
    ylabel="FIREWALL − MEMENTO (K)",
    title="Temperature difference at 400 µs",
)
bx.set(xlabel="Time (µs)", ylabel="Bond flux (MW/m²)", title="Heat flowing into EUROFER")
bx.legend(fontsize=7.2)
save(fig, "residuals")
