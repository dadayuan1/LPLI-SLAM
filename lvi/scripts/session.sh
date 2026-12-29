#!/usr/bin/env bash
# Entered only from replay.sh in its private mount namespace.
set -eo pipefail
[[ -n ${LVI_PARENT_NS:-} && $(readlink /proc/self/ns/mnt) != "$LVI_PARENT_NS" ]] || { echo "Use replay.sh for namespace isolation" >&2; exit 2; }
umask 077
root=$1; build=$2; site=$3; bag=$4; vocab=$5; out=$6; shift 6
native="$build/native"
fast="$build/install/lib/fast_lio/fastlio_mapping"
[[ -x $fast && -x $native/local_vi_ba && -r $native/liblidar_guided_orb_component.so ]] || { echo "Build first" >&2; exit 1; }
mount -t tmpfs -o size=768m,mode=1777 tmpfs /dev/shm
mount -t tmpfs -o size=512m,mode=1777 tmpfs /tmp
source /opt/ros/humble/setup.bash
source "$build/install/local_setup.bash"
python3 "$root/scripts/prepare.py" "$site" "$bag" "$vocab" "$out" --build "$build" "$@"
mount -t tmpfs -o size=64m,mode=700 tmpfs "$out/control"
cd "$out/replay"
launch="$out/launch"
export ROS_LOG_DIR="$out/ros-log" ROS_HOME="$out/ros-log"
export FASTRTPS_DEFAULT_PROFILES_FILE="$root/config/dds_shm.xml"
export AMENT_PREFIX_PATH="$out/overlay:$AMENT_PREFIX_PATH"
export LD_LIBRARY_PATH="$native:$LD_LIBRARY_PATH"
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 OPENCV_FOR_THREADS_NUM=2
export LVI_IMU_NOISE_CONTINUOUS=1 LVI_DEPTH_SCAN_COUNT=3 LVI_MATURE_OBSERVATION_TARGET=100
export LVI_BA_BARRIER_DIR="$out/control" LVI_BA_EXPORT_DIR="$out/data" LVI_DEPTH_STAGE_DIR="$out/data"
LVI_BOOTSTRAP_END_NS=$(sed -n '23p' "$out/stamps.txt")
LVI_TEST_END_NS=$(tail -1 "$out/stamps.txt")
export LVI_BOOTSTRAP_END_NS LVI_TEST_END_NS
export LVI_LIVE_BA_MODE=point-lines LVI_LIVE_BA_BINARY="$native/local_vi_ba"
export LVI_ORB_DEPTH_METHOD=guided LVI_GUIDED_DEPTH_SCOPE=orb LVI_GUIDED_DEPTH_DIR="$out/guided"
export LVI_BA_POINT_SYNC=0 LVI_BA_POINT_COVARIANCE=0 LVI_BA_POINT_CLEANUP=0
export LVI_BA_CLEANUP_PIXEL_CHI2=5.991 LVI_BA_CLEANUP_DEPTH_CHI2=6.635
export LVI_KF_COMMIT_TRACE="$PWD/kf_commit.csv" LVI_ADAPTIVE_KF_TRACE="$PWD/adaptive_kf.csv"
LVI_STAGE_DIAG_START_NS=$(head -1 "$out/stamps.txt")
export LVI_STAGE_DIAG_DIR="$out/stages" LVI_STAGE_DIAG_START_NS LVI_STAGE_DIAG_END_NS="$LVI_TEST_END_NS"
parameters=$(python3 -c 'import json,sys
p=json.load(open(sys.argv[1]))
span=p["initial_depth_span_m"]
print(p["visual_point_weight"], p["visual_line_weight"], p["ba_point_depth_weight"],
      span["early"], span["late"])' "$out/manifest.json")
read -r LVI_CONST_POINT LVI_CONST_LINE LVI_BA_DEPTH_WEIGHT LVI_INIT_SPAN_EARLY_M LVI_INIT_SPAN_LATE_M <<< "$parameters"
export LVI_BA_DEPTH_WEIGHT LVI_INIT_SPAN_EARLY_M LVI_INIT_SPAN_LATE_M
export HILTI_WAIT_MS=100 LVI_HISTORY_MASK=0 LVI_CONST_POINT LVI_CONST_LINE
echo "[LVI] visual_point_weight=$LVI_CONST_POINT visual_line_weight=$LVI_CONST_LINE"
for flag in BA_MARGINALIZE LIVE_BA_LINE_FRONTEND KF_EVENT_COMMIT SINGLE_SCAN_DEPTH ADAPTIVE_KF IMAGE_TRANSPORT_TRACE RT_TRACE DEPTH_MMAP LOCAL_MAPPING_LINES ESIKF_ONLY_VISUAL_POSE M0_USE_LIO M0_HOLD_KF V9_BIRTH_FROM_AUTH_POSE VIS_FAST_FRONTEND C2C5B_FAST_TRACK C2C5B2_ASYNC_DEPTH C2C5B2B_DELAYED_COMMIT C2C5C_REMOTE_DEPTH UNIFIED_STRICT_WORLD; do
    export "LVI_$flag=1"
done
preload="$native/liblvi_async_owner.so"
case "$site" in
    uzh)
        export LVI_BATCH_OWNER_IMU=1 ;;
    indoor02)
        preload="$native/snapshot.so:$preload"
        export LVI_BOUNDARY_IMU=1 LVI_IMU_NOISE_CONTINUOUS=0 N29_STAMPS="$out/stamps.txt" ;;
esac
# Site-specific tuning is confined to the historical benchmark.
if [[ -f "$root/NOVEMBER_PRESET" ]]; then
    if [[ "$site" == uzh ]]; then
        preload="$native/stable_decision.so:$native/stable_fusion.so:$native/stable_neighbors.so:$native/stable_reference.so:$native/stable_desc.so:$preload"
    elif [[ "$site" == oxford ]]; then
        preload="$native/initial_span_hook.so:$preload"
        LVI_INIT_SPAN_END_NS=$(python3 -c 'import json,sys;print(open(sys.argv[1]).read().splitlines()[min(int(json.load(open(sys.argv[2]))["initial_span_last_frame"]),int(json.load(open(sys.argv[2]))["frames"]))])' "$out/stamps.txt" "$out/manifest.json")
        export LVI_INIT_SPAN_END_NS
    fi
else
    # Reuse the ordered IMU preview subscription, with a single writer for propagation.
    export LVI_BATCH_OWNER_IMU=1
    preload="$native/initial_span_hook.so:$preload"
    export LVI_INIT_SPAN_END_NS="$LVI_BOOTSTRAP_END_NS"
fi
body=false
if [[ -d "$out/backend" ]]; then
    body=true
    export LVI_KF_BOW_DIR="$out/control/kf_bow" LVI_PROBE_DIR="$out/timing" LVI_VOCAB="$vocab"
    mkdir "$LVI_KF_BOW_DIR"
    fast="${fast}_loop"
    [[ -x "$fast" ]] || { echo "Missing loop-enabled frontend" >&2; exit 1; }
    preload="$native/mp_commit.so:$native/keyframe_bow.so:$preload"
    export LVI_FRONT_TREE_SOCKET=/tmp/lvi-tree.sock LVI_LIB_DIR="$native/lib"
    export LVI_BOW_BACKEND=native LVI_ORB_MATCH=hybrid LVI_PNP_ROTATION_PRIOR=adaptive
    export LVI_SC_SEQUENCE=1
fi
for file in ${preload//:/ }; do [[ -s $file ]] || { echo "Missing $file" >&2; exit 1; }; done
pids=()
cleanup() {
    local status=$?
    trap - EXIT
    for p in "${pids[@]}"; do
        # Use rclcpp's deferred TERM handler on FAST-LIO instead of its
        # custom INT handler, which invokes shutdown inside signal context.
        if [[ "$p" == "${lio:-}" ]]; then
            kill -TERM "$p" 2>/dev/null || true
        else
            kill -INT "$p" 2>/dev/null || true
        fi
    done
    for attempt in {1..300}; do
        if ! jobs -pr | grep -q .; then break; fi
        sleep .1
    done
    for p in "${pids[@]}"; do
        if kill -0 "$p" 2>/dev/null; then kill -KILL "$p" 2>/dev/null || true; status=1; fi
        wait "$p" || { code=$?; if (( code != 130 )); then status=1; fi; }
    done
    for f in /tmp/lvi_*.csv; do if [[ -f $f ]]; then cp "$f" .; fi; done
    printf '%s\n' "$status" > "$out/exit-code.txt"
    exit "$status"
}
trap cleanup EXIT
export LD_PRELOAD=libusb-1.0.so.0
LD_PRELOAD="$preload:$LD_PRELOAD" /opt/ros/humble/lib/rclcpp_components/component_container_mt --ros-args -r __node:=hilti_guide -p thread_num:=4 >guide.log 2>&1 &
guide=$!; pids+=("$guide")
python3 "$launch/info.py" >info.log 2>&1 &
pids+=($!)
python3 "$launch/watch.py" >tracks.log 2>&1 &
pids+=($!)
sleep 2
args=()
guide_parameters=$(python3 -c 'import sys,yaml;print(*(k+":="+str(v) for k,v in yaml.safe_load(open(sys.argv[1]))["/**"]["ros__parameters"].items()),sep=chr(10))' "$launch/guide.yaml")
while IFS= read -r arg; do args+=(-p "$arg"); done <<< "$guide_parameters"
for retry in {1..6}; do
    kill -0 "$guide"
    if ros2 component load --no-daemon --spin-time 2 /hilti_guide lidar_guided_orb LviGuideComponent "${args[@]}" >load.log 2>&1; then break; fi
    if [[ $retry == 6 ]]; then cat load.log >&2; exit 1; fi
    sleep 1
done
unset LVI_STAGE_DIAG_DIR
export LVI_V9C2C0_OWNER=1 LVI_V9C2C1_INPUTS=1 LVI_V9C2C2_EXEC=1 LVI_V9C2C3_EXEC=1 LVI_V9C2C3_LAG_MS=0 LVI_V9C2C4_INTERVALS=1 LVI_UNIFIED_DENSE_V1=1 LVI_C2C6_IMAGE_TIME_AUDIT=1
export LVI_REPLAY_FINISH_FILE="$out/control/finish_lvi"
if [[ ${LVI_ONLINE_REQUEST:-0} == 1 ]]; then export LVI_ONLINE_RING=1; fi
"$fast" --ros-args --params-file "$launch/base-dense.yaml" --params-file "$launch/fast.yaml" -p publish.scan_bodyframe_pub_en:="$body" >fastlio.log 2>&1 &
lio=$!; pids+=("$lio")
sleep 2
kill -0 "$lio"
if [[ $body == true ]]; then
    OMP_NUM_THREADS=1 PYTHONPATH="$out/backend:$PYTHONPATH" python3 -B -m lvi_loop.sidecar "$out" >loop.log 2>&1 &
    side=$!; pids+=("$side")
    for ((attempt=0;attempt<450;attempt++)); do
        [[ -f ../loop/READY ]] && break
        kill -0 "$side"
        sleep .1
    done
    [[ -f ../loop/READY ]]
fi
python3 -u "$launch/play_paced.py" "$bag" >play.log 2>&1 || { tail -25 play.log >&2; exit 1; }
if [[ $body == true ]]; then
    touch ../loop/STOP
    wait "$side"
    unset 'pids[-1]'
fi
sleep 3
kill -0 "$lio" "$guide"
# Stop FAST-LIO while its peers are still available. The successful path
# never sends a shutdown signal concurrently with the other participants.
touch "$LVI_REPLAY_FINISH_FILE"
for attempt in {1..600}; do
    if ! kill -0 "$lio" 2>/dev/null; then break; fi
    sleep .1
done
if kill -0 "$lio" 2>/dev/null; then
    echo "FAST-LIO did not exit after callback cancellation" >&2
    exit 1
fi
wait "$lio"
unset 'pids[-1]'
tail -3 play.log
