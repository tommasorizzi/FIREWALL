# DEMO limiter with tungsten armour on EUROFER97

This example processes the supplied JOREK impacts on the DEMO limiter and runs the layered FIREWALL heat solver with **0.5 mm** and **2 mm** of W. EUROFER97 fills the remainder of each 24 mm column. Both cases use the same paired mesh, incident particles and deposition lookup.

| Result | 0.5 mm W | 2 mm W |
|---|---:|---:|
| Struck triangles | 6,668 | 6,668 |
| Surface reaches 3695 K | 1,327 | 1,327 |
| Area reaching onset | 0.15121 m² | 0.15121 m² |
| Earliest crossing after first strike | 4.00 µs | 4.00 µs |
| Median applied fraction of deposit at onset | 11.14% | 11.14% |
| Maximum bond temperature through onset or simulation end | 1,715 K | 842 K |

The same triangles reach the W melt threshold at the same saved times in both cases. The bond temperature is evaluated through the first threshold sample for each melting face and through the simulation end for each other struck face. It is reconstructed between the two nodes bracketing the interface. In that interval, EUROFER nodes exceed the 873.15 K upper tabulation limit for conductivity and heat capacity on 729 triangles in the 0.5 mm case and zero in the 2 mm case.

- [Combined DEMO report](reference/DEMO_W_EUROFER_results.pdf)
- [Corrected paired-face loading footprint](reference/footprint_comparison.png)
- 0.5 mm W on EUROFER97. [Surface response](reference/run_EUROFER_W_0p5/wall_load_and_melt.png) · [Loading at onset](reference/run_EUROFER_W_0p5/loading_at_melt.png) · [Summary](reference/run_EUROFER_W_0p5/thermal_summary.json)
- 2 mm W on EUROFER97. [Surface response](reference/run_EUROFER_W_2/wall_load_and_melt.png) · [Loading at onset](reference/run_EUROFER_W_2/loading_at_melt.png) · [Summary](reference/run_EUROFER_W_2/thermal_summary.json)

## Original inputs

Use the two original files from the DEMO study. They are required to reproduce the runs. This repository distributes the configurations, analysis scripts, figures and numerical summaries. Obtain the DEMO inputs through the study's data owner.

| Required file | Expected content | SHA-256 |
|---|---|---|
| `wall_load_data_1e7.h5` | JOREK particle position, momentum, weight and loss time under `/particles` | `6833795cebd721b817ff13aabe92475f94e8919dc139cdce0b1c5ea73ab64778` |
| `tile-1e7.vtk` | DEMO wall grid with `pload` and `eload` cell data | `e208cf2b445d555b80ef51b2648cd13d664baaabb83a7b02da1406198ad98fb6` |

The runner uses the public FIREWALL J2 GEANT4 deposition lookup. The thermal calculation applies the tungsten profiles at all depths to compare the two material stacks under identical loading. The lookup's energy and angle domain is 0.5–50 MeV and 1–90°. The interpolator clips inputs outside those ranges. [Public lookup provenance](../docs/DATA_SOURCES.md)

## Reproduce the case

Build the solver and run from the repository root after installing the Python dependencies. Use a fresh output directory on a filesystem with room for the HDF5 histories and VTK outputs. Set `OMP_NUM_THREADS` to adjust the parallelism. The optional fourth argument to `run.sh` selects an alternate FIREWALL executable.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
python3 -m pip install numpy scipy h5py vtk matplotlib pandas
bash demo/run.sh /path/to/wall_load_data_1e7.h5 /path/to/tile-1e7.vtk build/demo_w_eurofer
```

Preprocessing registers the strike coordinates and momenta to the VTK frame. It reconciles mutually matched, same-facing cells with nearly coincident corners, then pools every marker from the two copies onto one thermal column. It checks all 72,562 original cell weights against the VTK particle-load field before pooling. The reference case has 36,281 physical faces and preserves 1,963,048 markers carrying 9.1630 MJ of incident kinetic energy. The paired input directory is shared by the two run folders.

Each calculation starts at 300 K. The depth spacing is nominally 5 µm near the surface and 100 µm deeper in the wall. The time step is 0.5 µs during impacts and 50 µs during cooling, with a shortened final step. Each marker delivers a rectangular 1 µs deposition pulse starting at its recorded arrival. The solver integrates the part of each pulse that overlaps each step. The temperature criterion is the first saved W surface sample at or above 3695 K. FIREWALL omits latent heat and melt motion.

## Result files

- `element_results.csv` contains one row per physical face, both original VTK IDs, the positive FIREWALL ID for struck faces, kinetic fluence, first threshold time and per-face loading at onset.
- `tile_firewall.vtk` contains the same cell data for ParaView. Use `surface_reached_3695K` as a threshold filter before coloring by melt time or loading fraction.
- `results.h5` contains the time axis, surface histories, layer thickness, bond-temperature and flux histories, and the complete depth profile on the maximum-fluence triangle.
- The loading figure distinguishes the incident kinetic energy of markers that have arrived, the energy already applied to the thermal solver, and the full profile energy assigned to markers that have arrived. Each fraction is normalized to that face's own full-event budget.
- `thermal_summary.json`, the solver and analysis logs, both per-case figures and the combined `DEMO_W_EUROFER_results.pdf` record the numerical results and plotting outputs.
