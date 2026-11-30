"""Exercise the layer inputs, diagnostics and interval-overlap source through the HDF5 CLI."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile

try:
    import h5py
    import numpy as np
except ImportError:
    sys.exit(77)


def run(binary, path, *extra, good=True):
    proc = subprocess.run(
        [
            str(binary),
            "--config",
            str(path / "config"),
            "--wall",
            str(path / "wall.h5"),
            "--part",
            str(path / "particles.h5"),
            "--interp",
            str(path / "source.h5"),
            "--out",
            str(path / "result.h5"),
            *extra,
        ],
        capture_output=True,
        text=True,
        env=dict(os.environ, OMP_NUM_THREADS="2"),
    )
    if good != (proc.returncode == 0):
        raise AssertionError(proc.stderr)


def smoke(binary, path, baseline=None):
    thickness = [0.0, 0.0005, 0.0014, 0.0, 0.00256]
    with h5py.File(path / "wall.h5", "w") as f:
        f["nodes"] = np.tile([0, 0, 0, 1, 0, 0, 0, 1, 0], (5, 1))
        f["w_thickness_m"] = thickness
    with h5py.File(path / "particles.h5", "w") as f:
        g = f.create_group("groups/001")
        g["i_elm"] = [-4, -1, -3, -2]
        g["t_loss"] = np.full(4, 0.35e-6)
        g["weight"] = np.full(4, 3.0e16)
        g["v"] = np.tile([0.0, 0.0, 1.0e6], (4, 1))
    with h5py.File(path / "source.h5", "w") as f:
        f["energies"], f["angles"], f["depths"] = [1.0], [90.0], [0.0, 3.0]
        f["profiles"] = np.ones((1, 1, 2))
    config = """T_ini: 872.9
L: 0.00256
L_sub: 2
delta_x1: 0.000032
delta_x2: 0.000064
t_start: 0
t_interm: 0
t_end: 3.5e-6
dt_small: 1e-6
dt_large: 1e-6
t_dep: 2.4e-6
"""
    (path / "config").write_text(config)
    args = ["--full_profile_walls", "1,2,3,4", "--store_all_times"]
    run(binary, path, *args)
    with h5py.File(path / "result.h5") as f:
        np.testing.assert_equal(f["wall_ids"][:], [1, 2, 3, 4])
        np.testing.assert_equal(f["w_thickness_m"][:], thickness[1:])
        assert f["times"][-1] == 3.5e-6 and f["full_profiles/depths"][-1] == 0.00256
        assert np.isfinite(f["interface_temperature_K"][:2, :]).all()
        assert np.isnan(f["interface_temperature_K"][2:, :]).all()
        assert np.isnan(f["interface_flux_W_m2"][2:, :]).all()
        assert np.isnan(f["energy_fraction"][2])
        np.testing.assert_equal(f["eurofer_over_873K_time_s"][:3], [1e-6] * 3)
        assert np.isnan(f["eurofer_over_873K_time_s"][3])
        history = f["full_profiles/1"][:]
        t_end = f["full_profiles/3"][-1, :]
        np.testing.assert_allclose(t_end, t_end[0], atol=1e-9, rtol=0)
        assert np.max(np.abs(history - f["full_profiles/2"][:])) > 0.01
        # Integral of rho Cp from initial to final pure-EUROFER temperature.
        t = np.linspace(872.9, t_end[0], 10001)
        rho = np.interp(t, [773.15, 873.15, 973.15], [7625, 7592, 7559])
        cp = np.interp(t, [773.15, 873.15], [660, 800])
        heat = np.sum(np.diff(t) * (rho[:-1] * cp[:-1] + rho[1:] * cp[1:]) * 0.5)
        np.testing.assert_allclose(heat, 3e16 * 1.602176634e-10 / 0.5, rtol=1e-8)
    (path / "config").write_text(config + "w_thickness_m: 0.0005\n")
    run(binary, path, good=False)
    with h5py.File(path / "wall.h5", "a") as f:
        del f["w_thickness_m"]
    run(binary, path, "--walls", "1", "--full_profile_walls", "1")
    with h5py.File(path / "result.h5") as f:
        np.testing.assert_equal(f["full_profiles/1"][:], history[-1])
        assert f["interface_flux_W_m2"].shape == (1,)
    (path / "config").write_text(config.replace("872.9", "3694") + "w_thickness_m: 0.00256\n")
    run(binary, path, "--walls", "1", "--store_all_times")
    with h5py.File(path / "result.h5") as f:
        surface = f["surf_temp"][0]
        crossing = np.flatnonzero(surface >= 3695.0)[0]
        fraction = (f["times"][crossing] - 0.35e-6) / 2.4e-6
        assert 0 < fraction < 1
        np.testing.assert_allclose(f["energy_fraction"][0], fraction, rtol=1e-12)
    (path / "config").write_text(config + "w_thickness_m: -0.001\n")
    run(binary, path, good=False)
    (path / "config").write_text(config)
    run(binary, path, *args)
    with h5py.File(path / "result.h5") as f:
        assert "w_thickness_m" not in f
        legacy = f["full_profiles/1"][:]
    if baseline:
        run(baseline, path, *args)
        with h5py.File(path / "result.h5") as f:
            np.testing.assert_array_equal(legacy, f["full_profiles/1"][:])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        smoke(
            Path(sys.argv[1]).resolve(),
            Path(directory),
            Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None,
        )
