#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "Usage: $0 JOREK_H5 WALL_VTK OUT_DIR [FIREWALL_EXECUTABLE]" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd)
particles=$(realpath -e "$1")
wall=$(realpath -e "$2")
out=$(realpath -m "$3")
solver=$(realpath -e "${4:-$root/build/firewall}")
maps="$root/tests/data/3deg7T.mat"
if [[ ! -x "$solver" ]]; then
    echo "FIREWALL executable missing: $solver" >&2
    exit 2
fi
if [[ ! -f "$maps" ]]; then
    python3 "$root/scripts/fetch_data.py" --only deposition-maps
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export OMP_MAX_ACTIVE_LEVELS=1
export OPENBLAS_NUM_THREADS=1
mkdir "$out"
paired="$out/paired"
mkdir "$paired"
python3 "$root/demo/prepare.py" --input "$particles" --vtk "$wall" --out "$paired" >"$paired/preparation.log"
python3 "$root/scripts/prepare_data.py" "$maps" "$paired/interpolation.h5"
python3 "$root/demo/footprint.py" --input "$particles" --vtk "$wall" --out "$paired" >"$paired/footprint.log"
top=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["top_fluence_firewall_id"])' "$paired/input_summary.json")
for thickness in 0p5 2; do
    run="$out/run_EUROFER_W_$thickness"
    mkdir "$run"
    cp "$root/demo/config_W_$thickness.txt" "$run/config.txt"
    for file in wall.h5 particles.h5 interpolation.h5 geometry.npz input_summary.json physical_wall.vtk face_pairs.csv footprint_comparison.png footprint_check.json; do
        ln -s "../paired/$file" "$run/$file"
    done
    "$solver" --config "$run/config.txt" --wall "$run/wall.h5" --part "$run/particles.h5" \
        --interp "$run/interpolation.h5" --store_all_times --full_profile_walls "$top" \
        --out "$run/results.h5" >"$run/firewall.log" 2>"$run/solver_warnings.log"
    python3 "$root/demo/analyze.py" --config "$run/config.txt" --out "$run" >"$run/analysis.log"
done
python3 "$root/demo/layered_report.py" "$out"
