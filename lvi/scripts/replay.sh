#!/usr/bin/env bash
set -eo pipefail
if (( $# < 4 )); then
    echo "Usage: $0 lab|uzh|oxford|indoor02 BAG_DIR ORBvoc.txt NEW_RUN_DIR [--frames N] [--loop off|on] [--local-ba off|on]" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd)
build=$(realpath "${LVI_BUILD:-$root/build}")
bag=$(realpath "$2")
vocab=$(realpath "$3")
out=$(realpath -m "$4")
site=$1
shift 4
if [[ -e "$out" || -L "$out" ]]; then echo "Output must be new: $out" >&2; exit 2; fi
for path in "$build" "$root" "$out" "$bag" "$vocab"; do
    if [[ "$path" == /tmp/* || "$path" == /dev/shm/* ]]; then
       echo "Private tmpfs would hide $path" >&2
       exit 2
    fi
done
if [[ $build =~ [[:space:]:] ]]; then echo "LD_PRELOAD needs a build path without whitespace or colon" >&2; exit 2; fi
bin=/usr/local/bin:/usr/bin:/bin
if [[ -n ${LVI_VENV:-} ]]; then
    [[ -x "$LVI_VENV/bin/python3" ]] || { echo "Invalid LVI_VENV" >&2; exit 2; }
    bin="$(realpath "$LVI_VENV")/bin:$bin"
fi
exec env -i LVI_ONLINE_REQUEST="${LVI_ONLINE_REQUEST:-0}" LVI_PARENT_NS="$(readlink /proc/self/ns/mnt)" HOME="$HOME" PATH="$bin" LANG=C.UTF-8 OPENBLAS_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID="${LVI_DOMAIN:-$((120+RANDOM%90))}" \
    unshare --user --map-root-user --mount --propagation private bash "$root/scripts/session.sh" \
    "$root" "$build" "$site" "$bag" "$vocab" "$out" "$@"
