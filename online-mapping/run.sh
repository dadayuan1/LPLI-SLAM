#!/usr/bin/env bash
# Keep the mapper and viewer off the localization thread.
set -euo pipefail
umask 077
usage() {
    echo "Usage: bash online-mapping/run.sh lab|oxford BAG_DIR ORBvoc.txt NEW_DIR [--record-only] [--headless] [--low-load] [--frames N] [--minimum M]" >&2
    exit 2
}
(( $# >= 4 )) || usage
site=$1; bag=$2; voc=$3; dest=$(realpath -m "$4"); shift 4
[[ $site == lab || $site == oxford ]] || usage
: "${LVI_LOCAL:?Use the assembled LVI tree}"
here=$(cd "$(dirname "$0")" && pwd -P)
case "$dest/" in
    "$(dirname "$here")/"*) echo "Keep recordings outside the source repository" >&2;exit 2 ;;
esac
py=${ONLINE_PYTHON:-${SEMANTIC_PYTHON:-python3}}
[[ -r "$LVI_LOCAL/scripts/replay.sh" && -r "$bag/full.db3" && -r "$voc" ]] || usage
front=()
mapper=()
flags=(--open --stay)
extra=()
load=()
record=0
frames=()
while (( $# ));do
    case "$1" in
        --record-only) record=1;shift ;;
        --headless) flags=(--grace "${LVI_VIEW_GRACE:-30}"); shift ;;
        --frames) (( $# >= 2 )) && [[ $2 =~ ^[1-9][0-9]*$ ]] || usage;frames=(--frames "$2");shift 2 ;;
        --low-load) load=(--low-load);shift ;;
        --minimum) (( $# >= 2 )) || usage;extra=(--minimum "$2");shift 2 ;;
        *) usage ;;
    esac
done
mkdir -p "$(dirname "$dest")"
mkdir "$dest"
if [[ ${LVI_WARM_BAG:-0} == 1 ]];then cat "$bag/full.db3" >/dev/null;fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ -n ${LVI_FRONT_CPUS:-} ]];then front=(taskset -c "$LVI_FRONT_CPUS");fi
if [[ -n ${LVI_MAPPER_CPUS:-} ]];then mapper=(taskset -c "$LVI_MAPPER_CPUS");fi
ready="$dest/cloud/url.txt"
complete="$dest/cloud/complete"
if (( record ));then
    ready="$dest/io.ready"
    complete="$dest/io.done"
    "${mapper[@]}" nice -n 15 "$py" -Bs "$here/scan_log.py" "$dest" &
else
    "${mapper[@]}" nice -n 12 "$py" -Bs "$here/cloud.py" "$dest/cloud" --profile "$site" --run "$dest/run" "${flags[@]}" "${extra[@]}" "${load[@]}" &
fi
pid=$!
cleanup() {
    if [[ -n $pid ]];then
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
for ((i=0;i<2400;++i));do
    [[ -f "$ready" ]] && break
    kill -0 "$pid" 2>/dev/null || { wait "$pid";exit 1; }
    sleep .05
done
[[ -f "$ready" ]] || { echo "Map startup timed out" >&2;exit 1; }
LVI_ONLINE_REQUEST=1 "${front[@]}" bash "$LVI_LOCAL/scripts/replay.sh" "$site" "$bag" "$voc" "$dest/run" --local-ba off --loop on "${frames[@]}"
wait "$pid"
pid=
test -s "$complete"
