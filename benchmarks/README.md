# Layered FIREWALL benchmark against MEMENTO

These cases compare heat conduction in a 24 mm slab with tungsten armour on EUROFER97. They prescribe the same depth-dependent volumetric power to both solvers. The benchmark follows the slab setup of Section III.A of the FIREWALL manuscript, with the homogeneous tungsten slab replaced by the two-layer material stack.

## Cases and published figures

Each row covers both 0.5 mm and 2 mm of W. The rest of the 24 mm column is EUROFER97.

| Suite | 1 MeV profile | 25 MeV profile | Comparison time | Results |
|---|---|---|---|---|
| `full_2deg` | 2°, 10 J | 2°, 40 J | FIREWALL W melt onset at 102.5 and 188.0 µs | [Combined figure deck](reference/full_2deg/comparison_deck.pdf) |
| `full_10deg` | 2°, 10 J | 10°, 40 J | FIREWALL W melt onset at 102.5 and 249.8 µs | [Manuscript-angle figures](reference/full_10deg/four_profiles.pdf) |
| `reduced_2deg` | 2°, 2 J | 2°, 8 J | End of the 1 ms pulse for all four solid-wall cases | [Overview](reference/reduced_2deg/four_profiles.pdf) |

Angles are measured from the surface tangent. Each energy in joules is the total energy deposited over a 1 ms rectangular pulse on a 1 mm² face. The **combined figure deck** includes the reduced-load overview and four separate views of the first **0.1 mm** at 1 ms. Each suite has a `metrics.csv` and compressed depth profiles. `firewall.tsv.gz` gives native FIREWALL depth and temperature. `comparison.csv.gz` gives depth in metres and temperatures in kelvin on MEMENTO's native cell centres. Its FIREWALL column comes from linear interpolation in depth.

For the reduced-load cases, the maximum difference between temperature profiles is 0.53–3.55 K. At full loading, the reference comparison uses the first FIREWALL timestep at which a W point reaches 3695 K. In these cases the surface reaches the threshold first.

## Numerical setup

Both solvers start at 300 K with insulated boundaries on a 1 × 1 × 24 mm slab. The deposition source is uniform along the face and held constant in time during the pulse. Its shape comes from a single column of the public `3deg7T.mat` tungsten GEANT4 lookup. The runner scales the physical depth-bin integral to the requested energy, including the full width of the first and last bins. It passes the same 2 µm depth-bin values to both solvers. At a FIREWALL node the forcing averages the adjoining bins, with the outer half-volumes using their own bin's value. This benchmark studies thermal response under prescribed deposition through the stack.

FIREWALL uses 2 µm depth spacing and a 0.1 µs implicit step. MEMENTO uses 2 µm cell-centre spacing with one 1 × 1 mm lateral cell, no adaptive refinement, and a 0.0125 µs explicit step. The first MEMENTO cell centre is 1 µm below the surface. The runner saves a MEMENTO plotfile at the exact FIREWALL comparison time and checks both its timestamp and energy audit. FIREWALL reports the melt criterion using its W nodes. MEMENTO also represents latent heat, so the two codes can treat the threshold region differently.

EUROFER conductivity and heat capacity are held at their 873.15 K table endpoints above that temperature. The 25 MeV full-load cases with 0.5 mm W exceed that range in the EUROFER. Relative L₂ errors in `metrics.csv` use the temperature norm over the full 24 mm. A second column normalizes by the temperature rise above 300 K.

## Reproduce the profiles

Build with CMake and install Python dependencies in your environment. Building MEMENTO requires MPI, Fortran and AMReX. The reference used the `JOREK_DEMO_MEMENTO` branch at `f62cf19a` with AMReX `66028f892b7d`. [Pinned MEMENTO and AMReX revisions and build commands](../tests/layered/README.md#regenerate-the-memento-references)

From the repository root, pick a fresh output directory for each suite. The runner saves the source, MEMENTO input, logs, native FIREWALL samples, common-depth comparison and per-case metrics. It accepts `--case MEV DEG W_MM` to run a single configuration. Omitting `--memento` runs FIREWALL and generates the matching MEMENTO input files.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
python3 -m pip install numpy scipy yt matplotlib
python3 scripts/fetch_data.py --only deposition-maps
python3 benchmarks/run_profiles.py reduced_2deg \
  --memento /path/to/swam --out build/memento_reduced
python3 benchmarks/plot_profiles.py build/memento_reduced build/memento_reduced/comparison.pdf
```

The automated verification suite also tests analytic steady conduction, transient enthalpy conservation and agreement with MEMENTO on three mesh resolutions for a manufactured source. [Automated checks and reference inputs](../tests/layered/README.md) · [Solver and verification report](../docs/layered-heat-solver.pdf)

The source lookup is attributed to the FIREWALL J2 dataset, published by V. J. Svensson under CC BY 4.0. The suite reconstructs the common volumetric source by normalizing that lookup. [FIREWALL J2 data](https://doi.org/10.5281/zenodo.18391920)
