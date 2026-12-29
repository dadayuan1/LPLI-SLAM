#!/usr/bin/env bash
# CPU-only, synthetic inputs. No ROS, training, model downloads or cloud services.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/.." && pwd -P)
work="$(dirname "$root")/lpli-demos"
wheels=
view=no
usage() {
  echo "Usage: bash tools/quickstart.sh [--open] [--work DIRECTORY] [--wheels DIRECTORY]"
}
while (( $# )); do
  case "$1" in
    --open) view=yes; shift ;;
    --work|--wheels)
      [[ $# -gt 1 && -n $2 ]] || { usage >&2; exit 2; }
      if [[ $1 == --work ]]; then work=$2; else wheels=$2; fi
      shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done
unset PYTHONPATH PYTHONHOME
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for name in python3.10 c++ cmake ctest; do
  command -v "$name" >/dev/null || { echo "Missing $name. See README.md." >&2; exit 2; }
done
if [[ $(uname -sm) != "Linux x86_64" ]]; then
  echo "This example uses CPython 3.10 wheels for Linux x86_64." >&2; exit 2
fi
work=$(realpath -m -- "$work")
case "$work/" in "$root/"*) echo 'Choose --work outside the source tree.' >&2; exit 2 ;; esac
pip_args=()
if [[ -n $wheels ]]; then
  [[ -d $wheels ]] || { echo "Missing wheel directory." >&2; exit 2; }
  pip_args=(--no-index --find-links "$(realpath -- "$wheels")")
fi
mkdir -p "$work"
dest=$(mktemp -d "$work/room-XXXXXXXX")
printf 'Demo output: %s\n' "$dest"
cd "$root"
echo '[1/5] Installing verified wheels in a new environment'
python3.10 -m venv "$dest/python"
py="$dest/python/bin/python"
"$py" -m pip --disable-pip-version-check install --only-binary=:all: --require-hashes \
    "${pip_args[@]}" -r semantic-mapping/requirements/linux-cp310.txt
"$py" -m pip check

echo '[2/5] Testing the loop retrieval library and a synthetic corridor'
cmake -S lvi/loop -B "$dest/sequence" -DPython3_EXECUTABLE="$py"
cmake --build "$dest/sequence" -j2
ctest --test-dir "$dest/sequence" --output-on-failure
(cd lvi/loop && LVI_LIB_DIR="$dest/sequence/lib" "$py" -B -m examples.corridor > "$dest/retrieval.json")

echo '[3/5] Replaying known poses and synthetic scans through the mapper'
"$py" -B tools/demo_room.py "$dest/cloud"
"$py" -B online-mapping/export.py "$dest/cloud" "$dest/export"

echo '[4/5] Building an independent example object map'
(cd semantic-mapping && "$py" -B -m semantic_mapping demo --out "$dest/objects")

echo '[5/5] Preparing the synthetic NeRF scene and counting rays without training'
(cd nerf-mapping && "$py" -B -m nerf_mapping prepare --cloud "$dest/cloud" --native --preview --out "$dest/scene" &&
  "$py" -B -m nerf_mapping plan --scene "$dest/scene" > "$dest/plan.json")
for artifact in retrieval.json export/map.ply export/trajectory.csv objects/index.html objects/objects.ply plan.json; do
  test -s "$dest/$artifact" || { echo "Missing demo output $artifact" >&2; exit 1; }
done
printf '\nSynthetic demo complete. Results: %s\nObject map: %s\n' "$dest" "$dest/objects/index.html"
printf 'Replay: %q -B %q %q --open\n' "$py" "$root/online-mapping/cloud.py" "$dest/cloud"
if [[ $view == yes ]]; then
  exec "$py" -B online-mapping/cloud.py "$dest/cloud" --open
fi
