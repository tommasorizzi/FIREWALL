"""Generate the common volumetric source and run the unmodified MEMENTO executable."""

import argparse
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent


def run(executable, directory, ny):
    directory.mkdir(parents=True, exist_ok=True)
    points = [tuple(map(float, row.split())) for row in (HERE / "source.tsv").read_text().splitlines()]
    # MEMENTO uses height above the base, FIREWALL uses depth below the surface.
    table = [(0.00256 - depth, q) for depth, q in reversed(points)] + [(0.004096, 0.0)]
    values = [0.0, 0.002] + [y for y, _ in table] + [0.0, 0.002]
    values += [q for _ in range(2) for _, q in table for _ in range(2)]
    (directory / "volumetric_flux.dat").write_text(
        f"2 {len(table)} 2\n" + "".join(f"{v:.16g}\n" for v in values)
    )
    inputs = (HERE / "memento_inputs").read_text().replace("8 128 8", f"8 {ny} 8")
    (directory / "inputs").write_text(inputs)
    with (directory / "memento.log").open("w") as log:
        subprocess.run(
            [executable, "inputs"],
            cwd=directory,
            env=dict(os.environ, OMP_NUM_THREADS="1"),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("swam", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("ny", type=int, choices=[64, 128, 256])
    a = p.parse_args()
    run(a.swam.resolve(), a.directory, a.ny)
