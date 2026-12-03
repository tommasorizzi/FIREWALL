"""Render a benchmark overview and four near-surface views from solved profiles."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages


def plot_case(ax, case, case_dir, zoom=False):
    depth, fw = np.loadtxt(case_dir / "firewall.tsv", unpack=True)
    centres, _, me = np.loadtxt(case_dir / "comparison.csv", delimiter=",", skiprows=1, unpack=True)
    width = case["armour_mm"]
    ax.plot(depth * 1000, fw, color="#bd4b2f", lw=2.4, label="FIREWALL")
    ax.plot(centres * 1000, me, color="#235877", lw=1.6, ls="--", label="MEMENTO")
    if zoom:
        ax.set_xlim(0, 0.1)
        shown = np.r_[fw[depth <= 0.0001], me[centres <= 0.0001]]
        ax.set_ylim(shown.min() - 0.06 * np.ptp(shown), shown.max() + 0.06 * np.ptp(shown))
    else:
        ax.axvspan(width, 24, color="#f4ece5", zorder=-5)
        ax.set_xscale("asinh", linear_width=0.075)
        ax.set_xticks([0, 0.05, 0.2, 0.5, 2, 8, 24], labels=["0", "0.05", "0.2", "0.5", "2", "8", "24"])
        ax.minorticks_off()
        ax.set(xlim=(0, 24), ylim=(200, 3890))
    event = "W melt onset" if case["melt_reached"] else "End of pulse"
    title = f"{case['energy_MeV']} MeV at {case['incidence_deg']}°, {width:g} mm W"
    ax.set(
        title=f"{title}\n{event} at {case['time_us']:g} µs",
        xlabel="Depth below surface (mm)",
        ylabel="Temperature (K)",
    )
    ax.legend(loc="upper right", frameon=False)
    ax.grid(axis="y", alpha=0.2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path, help="Suite output from run_profiles.py with MEMENTO results")
    parser.add_argument("pdf", type=Path)
    args = parser.parse_args()
    cases = [(p.parent, json.loads(p.read_text())) for p in args.suite.glob("run_*/metrics.json")]
    if not cases:
        parser.error("No completed cases with metrics.json")
    cases.sort(key=lambda c: (c[1]["energy_MeV"], c[1]["armour_mm"]))
    resolution = "Both solvers use 2 µm depth spacing. FIREWALL steps by 0.1 µs and MEMENTO by 0.0125 µs."
    with PdfPages(args.pdf) as pdf:
        fig, axes = plt.subplots((len(cases) + 1) // 2, 2, figsize=(10, 7.4), layout="constrained")
        for ax, (directory, case) in zip(axes.flat, cases):
            plot_case(ax, case, directory)
        for ax in list(axes.flat)[len(cases) :]:
            ax.set_visible(False)
        fig.suptitle("Layered FIREWALL and MEMENTO temperature profiles")
        fig.supxlabel(resolution, fontsize=9)
        pdf.savefig(fig)
        plt.close(fig)
        for directory, case in cases:
            fig, ax = plt.subplots(figsize=(10, 7.4), layout="constrained")
            plot_case(ax, case, directory, zoom=True)
            fig.suptitle("First 0.1 mm below the tungsten surface")
            fig.supxlabel(resolution, fontsize=9)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
