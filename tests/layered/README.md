# W / EUROFER97 heat benchmarks

The three CTest physics checks call the production implicit heat step directly. They write CSV files in the CMake build directory. The default suite also includes a small HDF5 CLI regression using Python, NumPy and h5py.

| CTest | Input and comparison |
| --- | --- |
| layered_steady | Constant-property slab with fixed end temperatures. Compare each node, the reconstructed bond temperature and heat flux against the piecewise-linear exact solution. |
| layered_conservation | Insulated nonlinear slab with three spatial pulse distributions. Independently integrate stored enthalpy in both materials and the flux through the bond. |
| layered_memento | A prescribed volumetric source shared with the explicit MEMENTO solver. Compare four temperature profiles and the reconstructed bond flux at three resolutions, using native and matched temperature points. |

From the FIREWALL repository root, build and run the checks.

    cmake -S . -B build -DBUILD_TESTING=ON
    cmake --build build -j
    ctest --test-dir build --output-on-failure

The CTest comparison reads committed reference profiles. Each row contains a MEMENTO solid cell centre in metres followed by its temperature in kelvin at 0, 100, 200, 300 and 400 microseconds. The filename suffix is the number of depth cells in the entire MEMENTO domain, including the space above the slab.

## Regenerate the MEMENTO references

The reference used the unmodified Fortran code from the following revisions.

- [SWAM_TR JOREK_DEMO_MEMENTO at f62cf19a](https://github.com/tommasorizzi/SWAM_TR/tree/f62cf19a376cc2118eb18e52aaacda9a84eb7bb2/src_3D)
- [AMReX at 66028f892b7d](https://github.com/AMReX-Codes/amrex/tree/66028f892b7d0e0902ffe821e10fcc0915ab1cda)

On GNU/Linux with CMake 3.31, GNU 11, Ninja and Open MPI, the following commands build the same solver from checkouts of those revisions. Run in a scratch directory containing the AMReX checkout named amrex and the MEMENTO checkout named SWAM_TR.

    prefix="$PWD/am-install"
    cmake -S amrex -B am-build -G Ninja -DCMAKE_INSTALL_PREFIX="$prefix" \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE='-O0 -DNDEBUG' \
      -DAMReX_FORTRAN=ON -DAMReX_FORTRAN_INTERFACES=ON -DAMReX_OMP=ON \
      -DAMReX_PARTICLES=OFF -DAMReX_LINEAR_SOLVERS_EM=OFF -DAMReX_LINEAR_SOLVERS_INCFLO=OFF
    cmake --build am-build -j4
    cmake --install am-build
    make -C SWAM_TR/src_3D -j4 AMREX_LIBRARY_HOME="$prefix" \
      LINK_FLAGS="$prefix/lib/libamrex_3d.a -lmpi_cxx -lstdc++ -ldl"

From this fixture directory, select fresh output directories and provide the absolute path to the resulting swam executable. Extraction requires NumPy and yt.

    for n in 64 128 256; do
      python3 run_memento.py /path/to/swam /tmp/slab-$n "$n"
      python3 extract_reference.py /tmp/slab-$n memento_$n.tsv
    done

Both solvers use source.tsv. Its columns are inward depth in metres and power density in W/m³. The generator transforms depth to MEMENTO height, extrudes the table across the lateral plane, and sets the number of cells in memento_inputs. It uses one MPI rank and one OpenMP thread. The extractor checks the solid mask, uniformity across the lateral plane, output times and deposited energy. The physical solid depth is 2.56 mm and the integrated load is 19,200 J/m². The source file SHA-256 is 761069130c0f02b46eb72c620d3b533c3becb01e3d48165e41a1e4e7fbfb5f20. The generated volumetric_flux.dat SHA-256 is 099c56f395fb126ff2964ddc688f211215c2c32e384ac61c860713b0500fb6fe at all three resolutions.

## Rebuild the illustrated report

After running CTest, execute these commands in the FIREWALL repository root. The figure generator uses NumPy and Matplotlib. The TeX source uses pdfLaTeX.

    python3 docs/layered/figures.py build
    cd build/layered-report
    pdflatex -halt-on-error ../../docs/layered/report.tex
    pdflatex -halt-on-error ../../docs/layered/report.tex
    cp report.pdf ../../docs/layered-heat-solver.pdf
