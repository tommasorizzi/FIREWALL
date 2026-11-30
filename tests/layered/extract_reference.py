"""Extract one solid centreline and check lateral uniformity of the MEMENTO run."""

import argparse
from pathlib import Path
import numpy as np
import yt


def extract(run, output):
    yt.set_log_level(40)
    profiles = []
    for folder in sorted(run.glob("plt_temperature_*")):
        ds = yt.load(str(folder))
        grid = ds.covering_grid(0, ds.domain_left_edge, ds.domain_dimensions)
        t = grid[("boxlib", "Temperature")].d
        ny = t.shape[1]
        depth = 0.00256 - (np.arange(ny) + 0.5) * 0.004096 / ny
        solid = depth > 0
        mask_ds = yt.load(str(run / folder.name.replace("temperature", "idomain")))
        mask = mask_ds.covering_grid(0, mask_ds.domain_left_edge, mask_ds.domain_dimensions)[
            ("boxlib", "idomain")
        ].d
        if not np.all((mask > 0) == solid[None, :, None]):
            raise ValueError("MEMENTO discrete solid boundary does not match FIREWALL")
        spread = np.ptp(t[:, solid, :], axis=(0, 2)).max()
        if spread > 1.0e-7:
            raise ValueError(f"Temperature varies laterally by {spread} K")
        profiles.append((float(ds.current_time.d), t[4, solid, 4][::-1]))
    times, temps = zip(*profiles)
    np.testing.assert_allclose(times, np.arange(5) * 1.0e-4, atol=1.0e-13)
    area = 0.002**2
    deposited = np.loadtxt(run / "heat_fluxes.dat", skiprows=1)[-1, -1] / area
    np.testing.assert_allclose(deposited, 19200.0, rtol=1.0e-6)
    np.savetxt(
        output,
        np.column_stack([depth[solid][::-1], *temps]),
        fmt="%.12g",
        header="depth_m   initial_K   100us_K   200us_K   300us_K   400us_K",
    )
    print(output, "peak K", np.max(temps), "applied J/m2", deposited)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    extract(args.run, args.output)
