#!/usr/bin/env bash
set -eo pipefail
unset AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH ROS_PACKAGE_PATH ROS_DISTRO ROS_VERSION ROS_PYTHON_VERSION
root=$(cd "$(dirname "$0")/.." && pwd)
if [[ ! -f "$root/src/fast_lio/include/ikd-Tree/ikd_Tree.cpp" || ! -f "$root/src/orb/Thirdparty/DBoW2/DBoW2/BowVector.cpp" ]]; then echo "Run scripts/materialize.py and build from its destination" >&2; exit 2; fi
out=$(realpath -m "${1:-$root/build}")
mkdir -p "$out"
cd "$out"
source /opt/ros/humble/setup.bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export CMAKE_BUILD_PARALLEL_LEVEL=${JOBS:-2}
export MAKEFLAGS="-j${CMAKE_BUILD_PARALLEL_LEVEL}"
colcon --log-base log build --merge-install --base-paths "$root/src/livox" "$root/src/interfaces" "$root/src/fast_lio" --executor sequential --cmake-args -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE=/usr/bin/python3
source install/local_setup.bash
cmake -S "$root" -B native -G Ninja -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE=/usr/bin/python3
cmake --build native
ctest --test-dir native --output-on-failure
