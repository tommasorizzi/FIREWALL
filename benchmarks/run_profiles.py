"""Run the same GEANT4 depth-bin heating in FIREWALL and MEMENTO."""

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
SUITES = {
    "full_2deg": [(1, 2, 10), (25, 2, 40)],
    "full_10deg": [(1, 2, 10), (25, 10, 40)],
    "reduced_2deg": [(1, 2, 2), (25, 2, 8)],
}
DEPTH_STEP = 2e-6
AREA = 1e-6
DURATION = 1e-3
SLAB = 0.024
MEMENTO_CELLS = 12016


def common_source(maps, energy, angle, joules):
    index = np.flatnonzero((maps[0, 1:] == energy) & (maps[1, 1:] == angle)).item() + 1
    depth, profile = maps[2:, 0] * 1e-3, maps[2:, index]
    np.testing.assert_allclose(depth, (np.arange(12000) + 0.5) * DEPTH_STEP, rtol=0, atol=1e-14)
    if np.min(profile) < 0:
        raise ValueError("Negative power in GEANT4 lookup")
    power = profile * (joules / (AREA * DURATION)) / (profile.sum() * DEPTH_STEP)
    return depth, power


def memento_inputs(run, depth, power, thickness, step, time):
    # Laterally uniform table in MEMENTO's height-above-base coordinates.
    y = np.r_[0, SLAB - depth[::-1], SLAB, 0.024032]
    values = np.r_[power[-1], power[::-1], power[0], 0]
    with (run / "volumetric_flux.dat").open("w") as f:
        print(2, len(y), 2, file=f)
        np.savetxt(f, np.r_[[0, 0.001], y, [0, 0.001], np.tile(np.repeat(values, 2), 2)], fmt="%.17g")
    template = (ROOT / "tests/layered/memento_inputs").read_text()
    settings = {
        "time.max_step": step * 8,
        "time.dt": "1.25e-8",
        "time.stop_time": time + 1e-12,
        "geometry.prob_hi": "0.001 0.024032 0.001",
        "amr.n_cell": f"1 {MEMENTO_CELLS} 1",
        "amr.blocking_factor": 1,
        "amr.max_grid_size": 16384,
        "heat.temp_init": 300,
        "sw.surf_pos_init": SLAB - 1e-12,
        "material.layer": f"1 0 {SLAB - thickness:.10f} 0.0005 0.0005 90 90 4",
        "heat.volumetric_params": "0 0.001",
        "io.plot_int": step * 8,
    }
    for key, value in settings.items():
        template, replaced = re.subn(
            r"^" + re.escape(key) + r" = .*$", f"{key} = {value}", template, flags=re.MULTILINE
        )
        if replaced != 1:
            raise ValueError(f"Expected one setting named {key}")
    (run / "inputs").write_text(template)


def extract(run, energy, angle, thickness, joules, event):
    """Compare native samples at the same time and audit the integrated source."""
    import yt

    yt.set_log_level(40)
    step, time, previous, peak, _, surface = event
    fw_depth, fw = np.loadtxt(run / "firewall.tsv", unpack=True)

    def plot_field(folder, field):
        ds = yt.load(str(run / f"plt_{folder}_00001"))
        np.testing.assert_allclose(float(ds.current_time.d), time, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(ds.domain_dimensions, [1, MEMENTO_CELLS, 1])
        return ds.covering_grid(0, ds.domain_left_edge, ds.domain_dimensions)[("boxlib", field)].d[0, :, 0]

    temp = plot_field("temperature", "Temperature")
    solid = plot_field("idomain", "idomain") > 0
    y = (0.5 + np.arange(temp.size)) * DEPTH_STEP
    np.testing.assert_array_equal(solid, y < SLAB)
    depths = (SLAB - y[solid])[::-1]
    me = temp[solid][::-1]
    fw_at_centres = np.interp(depths, fw_depth, fw)
    delta = fw_at_centres - me
    if not np.all(np.isfinite(delta)):
        raise ValueError("Non-finite profile temperatures")
    flux = np.loadtxt(run / "heat_fluxes.dat", skiprows=1)[-1]
    np.testing.assert_allclose(flux[-1], joules * time / DURATION, rtol=1e-6)
    np.testing.assert_allclose(flux[1:-1], 0, atol=1e-12)
    np.savetxt(
        run / "comparison.csv",
        np.c_[depths, fw_at_centres, me],
        delimiter=",",
        header="depth_m,FIREWALL_K,MEMENTO_K",
        comments="",
        fmt="%.12g",
    )
    metrics = {
        "energy_MeV": energy,
        "incidence_deg": angle,
        "armour_mm": thickness * 1000,
        "time_us": time * 1e6,
        "step": int(step),
        "melt_reached": bool(peak >= 3695),
        "previous_max_W_K": previous,
        "firewall_surface_K": surface,
        "memento_first_centre_K": me[0],
        "delivered_J": flux[-1],
        "relative_L2_T_percent": 100 * np.linalg.norm(delta) / np.linalg.norm(me),
        "relative_L2_rise_percent": 100 * np.linalg.norm(delta) / np.linalg.norm(me - 300),
        "peak_difference_K": np.max(abs(delta)),
        "peak_difference_depth_mm": depths[np.argmax(abs(delta))] * 1000,
        "firewall_peak_EUROFER_K": fw[fw_depth > thickness].max(),
        "memento_peak_EUROFER_K": me[depths > thickness].max(),
    }
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--memento", type=Path, help="Path to the compiled MEMENTO swam executable")
    parser.add_argument("--driver", type=Path, default=ROOT / "build/layered_profile_bench")
    parser.add_argument("--maps", type=Path, default=ROOT / "tests/data/3deg7T.mat")
    parser.add_argument("--out", type=Path, required=True, help="New directory for the suite")
    parser.add_argument(
        "--case", nargs=3, type=float, metavar=("MEV", "DEG", "W_MM"), help="Run one case from the suite"
    )
    args = parser.parse_args()
    digest = hashlib.sha256(args.maps.read_bytes()).hexdigest()
    if digest != "922d743a4b68a8a34e044fcca8e7338e414214db3daa3b0d51921687b232d94d":
        parser.error("Unexpected 3deg7T.mat checksum")
    cases = [
        (energy, angle, joules, width) for energy, angle, joules in SUITES[args.suite] for width in (0.5, 2)
    ]
    if args.case:
        cases = [c for c in cases if [c[0], c[1], c[3]] == args.case]
        if not cases:
            parser.error("--case does not match the selected suite")
    maps = loadmat(args.maps)["MAPS"]
    args.out.mkdir(parents=True, exist_ok=False)
    for energy, angle, joules, width in cases:
        thickness = width / 1000
        run = args.out / f"run_{energy}_{angle}_{thickness:g}"
        run.mkdir()
        depth, power = common_source(maps, energy, angle, joules)
        np.savetxt(run / "source.tsv", np.c_[depth, power], fmt="%.17g")
        with (run / "event.txt").open("w") as log:
            subprocess.run(
                [args.driver.resolve(), "source.tsv", str(thickness), "firewall.tsv"],
                cwd=run,
                stdout=log,
                check=True,
            )
        event = np.loadtxt(run / "event.txt")
        step, time, previous, peak, _, _ = event
        if not (previous < 3695 and (peak >= 3695 or time == DURATION)):
            raise ValueError(f"Unexpected comparison time in {run}")
        memento_inputs(run, depth, power, thickness, int(step), time)
        print(f"{run}: compare at {1e6 * time:g} µs", flush=True)
        if args.memento:
            with (run / "memento.log").open("w") as log:
                subprocess.run(
                    [args.memento.resolve(), "inputs"],
                    cwd=run,
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=dict(os.environ, OMP_NUM_THREADS="1"),
                )
            extract(run, energy, angle, thickness, joules, event)


if __name__ == "__main__":
    main()
