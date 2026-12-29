# LPLI-SLAM · 曝光同步前端、局部 BA 与回环

面向曝光时刻的相机、激光雷达、IMU 紧耦合定位。前端提取 ORB 点与 ELSED 线，FAST-LIO 统一维护滤波状态和局部地图。局部 BA 和可选回环各自提供独立输出。重建端可以直接导出按曝光对齐的相机关键帧位姿。

这是 Linux 下的 ROS 2 标准化回放工程。LAB、Oxford、UZH 和 Indoor02 共享[一套默认算法参数](config/default.yaml)。[传感器示例](config/sensors/)只提供合成标定和输入规格。实测数据、标定、词典、采集驱动 SDK、预编译模块和模型均留在仓库外。先读 [许可范围](LICENSE)、[第三方清单](THIRD_PARTY.md) 和 [修改记录](docs/changes.md)。

- [系统结构、时间戳、标定、滤波与重建接口](docs/architecture.md)
- [配置准备与精度验收](docs/validation.md) · [回环接口与回放结果](docs/loop.md)
- [逐文件来源](docs/upstream.json) 和 [外部依赖锁](sources.lock.json)

首次使用 LAB 可按[从原始 ROS 1 包到在线地图](../docs/lab.md)生成回放数据和公开标定配置。

## 选择运行方式

**默认关闭局部 BA 和回环。** 两个开关相互独立。回环只有一套基线策略，用 `--loop on` 启用，用 `--loop off` 关闭。在线建图入口自动启用回环。所有模式均保留相机点线、雷达和 IMU 联合滤波、前端建图与关键帧提交。

| 回放参数 | 局部输出 | 回环图节点来源 |
| --- | --- | --- |
| 省略两个开关 | 原生里程计 | 关闭回环 |
| `--loop on` | 原生里程计 | 曝光时刻的 `/Odometry` |
| `--local-ba on` | 原生里程计与局部 BA 位姿 | 关闭回环 |
| `--local-ba on --loop on` | 原生里程计与局部 BA 位姿 | `/lvi/local_ba_pose` |

LAB、UZH、Oxford 可显式启用 10 帧局部 BA 和雷达参考图。Indoor02 只支持原生里程计。回环开启时发布只读扫描、查树接口、词袋和地图点注销批次。全局修正不会写回滤波器、前端地图或局部 BA。原有独立回环入口已移除。ORB 内部线程只维护关键帧词袋索引。

[回环算法与合成样例](loop/README.md)介绍常规 SC、ORB 词袋、线检索、有效历史地图点 PnP、单向配准、固定平面验证和独立确认。长走廊时序检索在线至多补查一个候选。离线固定 SC 前四的比较只用于评测。

## 默认配置与传感器

常规回放只维护一份 `lvi/config/default.yaml`。其中 `base`、`fast`、`guide`、`camera` 和 `profile` 分别提供激光预处理与局部地图、联合滤波、视觉引导、图像特征提取及局部 BA 等设置。各站点保留各自的传感器标定、输入时钟和数据读取方式。

| 环节 | 统一默认值 |
|---|---|
| 激光匹配 | 盲区 0.5 m，去畸变后每 5 个点取 1 个用于匹配，扫描体素 0.50 m，局部地图体素 0.10 m |
| 点线视觉 | ORB 初始化前 22 帧深度跨度上限 5 cm，仍未初始化时放宽至 10 cm，ELSED 梯度阈值 70，关键帧新线最短 35 px |
| 联合更新 | 点、线信息倍率均为 96，同曝光激光与视觉包[最多等待 40 ms](docs/architecture.md#同一曝光的联合等待)，齐备即可更新 |
| 可选局部 BA | 参考图点云采样步长 2，雷达窗口体素 0.55 m |

换用其他站点时，按[配置准备](docs/validation.md#私有工作区)提供实测传感器 JSON，回放参数继续使用 `lab`、`oxford`、`uzh` 或 `indoor02`。查看[站点差异和标定](docs/architecture.md#站点差异和标定)了解输入和时钟约束。历史 `--november` 对照另行组装。

## 工作目录

本页命令从**合并仓库根目录 `LPLI-SLAM/`** 执行。[实时建图入口](../online-mapping/README.md)会使用这里组装的定位程序。在同一个普通用户 Bash 终端中先设置路径。默认将所有本机文件放在与仓库同级的 `lvi-work/`，其中 `lvi-local/` 是组装后的私有源码。

```bash
umask 077
export LVI_WORK="$(dirname "$(pwd -P)")/lvi-work"
export LVI_LOCAL="$LVI_WORK/lvi-local"
export LVI_BUILD="$LVI_WORK/lvi-build" LVI_VENV="$LVI_WORK/lvi-python"
mkdir -p "$LVI_WORK"
```

需要自选路径时，在第一行将 `LVI_WORK` 改为仓库外的绝对目录。回放会挂载私有 `/tmp` 和 `/dev/shm`，工作区、Python 环境、输入及其实际链接目标都要避开这两个位置。构建路径不能含空白或冒号。

## 无数据快速验证

只需 CMake 3.20+、C++17、Python 3.10 和 NumPy。下面仅在子 shell 内进入回环目录，结束后仍在仓库根目录。需要单独安装 Python 依赖时可用[回环示例的虚拟环境](loop/README.md#六帧检索)。

```bash
cmake -S lvi/loop -B "$LVI_WORK/lvi-sequence" -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build "$LVI_WORK/lvi-sequence" -j2
ctest --test-dir "$LVI_WORK/lvi-sequence" --output-on-failure
(cd lvi/loop && LVI_LIB_DIR="$LVI_WORK/lvi-sequence/lib" python3 -B -m examples.corridor)
```

## 从源码构建

本次环境为 Ubuntu 22.04 x86_64、ROS 2 Humble、GCC 11、Python 3.10。需要 AVX2、OpenMP、CMake 3.20+、Ninja、colcon、ament、ROSIDL、rclcpp_components、rclpy、cv_bridge、tf2、pcl_ros、pcl_conversions、消息包及 ros2component。C++ 库包括 Eigen3、PCL、OpenCV 4.5.4 含 contrib 的 line_descriptor、Boost serialization、OpenSSL、GL、GLEW、EGL、libusb、SuiteSparse/CHOLMOD、Pangolin 和 Ceres。g2o 和 Sophus 使用树内版本，DBoW2 与 ikd-Tree 在构建前按哈希取回。

以下为已有 ROS 2 Humble apt 源时的依赖安装参考。当前机器使用已安装的 **Pangolin 0.5**（提供 libpangolin）和 **Ceres 2.3.0**（含 SuiteSparse），需单独提供兼容的 CMake 配置。未在纯净系统上验证安装步骤。

```bash
sudo apt install build-essential pkg-config cmake ninja-build python3-colcon-common-extensions \
  python3-venv python3-opencv python3-yaml python3-numpy python3-scipy libeigen3-dev libpcl-dev \
  libopencv-dev libopencv-contrib-dev libboost-serialization-dev libssl-dev \
  libgl1-mesa-dev libglew-dev libegl1-mesa-dev libusb-1.0-0 libsuitesparse-dev \
  ros-humble-ros-base ros-humble-ros2component ros-humble-cv-bridge \
  ros-humble-pcl-ros ros-humble-pcl-conversions ros-humble-tf2-ros
```

沿用[工作目录](#工作目录)中设置的变量。无需加载原机器的 ROS 工作区。Release 使用工具链的默认优化级别。16 GB 内存的机器建议从 `JOBS=1` 开始，避免两个 FAST-LIO 目标同时实例化模板。

```bash
/usr/bin/python3 -m venv --system-site-packages "$LVI_VENV"
"$LVI_VENV/bin/python3" -m pip install -r lvi/requirements.txt
source "$LVI_VENV/bin/activate"
bash lvi/scripts/check.sh
```

准备实测回放时，先按[配置说明](docs/validation.md#私有工作区)填写 `$LVI_WORK/private-profiles/<site>.json`。已有的六文件标定目录 `$LVI_WORK/private-profiles/<site>/` 也可导入，同一站点只保留一种格式。只需编译和运行测试时，省略下面的 `--profiles` 及其参数。旧工作区升级时使用新的 `LVI_LOCAL` 和 `LVI_BUILD` 目录重新组装与构建。

```bash
python3 -B lvi/scripts/materialize.py "$LVI_LOCAL" --profiles "$LVI_WORK/private-profiles"
JOBS=1 bash "$LVI_LOCAL/scripts/build.sh" "$LVI_BUILD"
# build.sh 会运行全部测试。单独重跑时先加载 ROS 2 环境
source /opt/ros/humble/setup.bash
source "$LVI_BUILD/install/local_setup.bash"
ctest --test-dir "$LVI_BUILD/native" --output-on-failure
```

如果 CMake 报告 `pangolin` 的头文件路径已不存在，请检查 `$LVI_BUILD/native/CMakeCache.txt` 中的 `Pangolin_DIR`。旧的用户包注册表可能优先指向失效的源码目录。已有完整系统安装时，可以在全新构建目录中为单次构建指定独立的 HOME，避免修改用户配置。

```bash
mkdir -p "$LVI_WORK/build-home"
export LVI_BUILD="$LVI_WORK/lvi-build-clean"
HOME="$LVI_WORK/build-home" JOBS=1 bash "$LVI_LOCAL/scripts/build.sh" "$LVI_BUILD"
```

离线组装时可给 `materialize.py` 加 `--mirror "$LVI_WORK/mirror"`，清单更新后需重新准备镜像，包含 ikd-Tree 的 LICENSE、DBoW2 的 LICENSE.txt 和锁文件所列的其余 `src/…` 相对路径。组装目录含外部代码和本地配置，请勿提交。构建和回放均直接调用组装目录中的脚本。

组装时先核验 19 个上游文件，再复制一份供两个前端目标共用的 ikd-Tree，并应用[接口修改清单](loop/adapters/ikd/edits.json)和五邻点查询实现。每项的 start 是原文件从零开始的行号，remove 表示删除行数，insert 中的整数引用原行，字符串是新增行。组装前后均按 SHA-256 检查。仅启用回环的目标编入只读查树接口。在线接口及故障检查见[接入说明](docs/loop.md)。

构建脚本先按依赖编译两个消息包和 fast_lio，再编译视觉组件、策略库、BA 和回环计算库，最后执行 CTest。示例显式指定 `$LVI_BUILD`，回放也使用这个目录。完整构建的 CTest 使用系统 Python，需有 NumPy、SciPy、PyYAML 和带 line_descriptor 的 OpenCV。独立 Livox 包只生成消息，避免与实机同名驱动工作区混用。回放以 LVI_VENV 指定解释器目录，留空使用系统 PATH。CMake 的 ROS 代码生成固定使用系统 Python。

## 启动和验收

在仓库根目录沿用前述工作区和已导入真实标定的构建。将 BAG、VOCAB 设为已有输入的绝对路径，RUN 必须是新目录。输入目录含单个已关闭、无待提交 WAL 的 full.db3。词典使用本地有权使用的 ORBvoc.txt。回放前先读[输入契约](docs/architecture.md#输入契约)。官方原包需要先完成相机校正、时钟和雷达切包转换，本目录从转换后的接口开始。

```bash
export BAG="$LVI_WORK/inputs/lab" VOCAB="$LVI_WORK/inputs/ORBvoc.txt"
export RUN="$LVI_WORK/runs/lab-100"
bash "$LVI_LOCAL/scripts/replay.sh" lab "$BAG" "$VOCAB" "$RUN" --frames 100 --loop on
python3 -B "$LVI_LOCAL/scripts/verify_run.py" "$RUN"
python3 -B "$LVI_LOCAL/scripts/export_trajectory.py" "$RUN" "$RUN/cameras.csv"
```

- 每次回放从 `$LVI_LOCAL/config/default.yaml` 和组装后的站点传感器文件生成 `$RUN/launch/` 中的七份配置。可结合 `$RUN/manifest.json` 核对本次实际设置。仓库中的修改不会自动同步到已有私有工作区。
- 省略 --frames 会播放到包内最后一张图，至少需要 23 帧，短片段还可能不足以建立视觉地图。Oxford 可先跑 200 帧。视觉初始化受输入和调度影响，帧数本身不保证能建立地图。
- `--local-ba off` 和 `--loop off` 均为默认值。用新目录运行 `--loop on` 后查看 `$RUN/loop/`。短片段可能没有闭环边，检查 `events.jsonl` 确认实际提交数。
- 只对可信本地输入运行。脚本清理继承的实验变量，使用独立用户与挂载命名空间，临时隔离 /tmp、/dev/shm 和控制文件。需要 Linux 允许普通用户 unshare 与私有 tmpfs，禁止直接执行 session.sh。不要把源码、构建、环境、词典、数据及输出放进上述两个临时目录。构建路径避免空格和冒号。
- ROS 仅本机通信。可用 LVI_DOMAIN 指定本机未占用的 ROS 域。建议串行验收，避免不同任务争用 CPU 影响实时调度。每次必须使用全新 RUN。输出里有原始时间、位姿、图像衍生物和本机路径，应保留在私有目录。
- 先看 exit-code.txt、replay/play.log，再查 replay/load.log、guide.log、tracks.log、fastlio.log、loop.log 和启用局部 BA 后的根目录 solver.log。没有通过 verify_run 时不要把结果用作精度基线。已知限制和排错见[验证记录](docs/validation.md)。

## 交付边界

完整相机和雷达厂商驱动、实机参数、设备配置不随包提供。未执行实机采集、语义推理或场景重建。默认重建导出只取滤波原生轨迹。更改回环参考系、使用 BA 轨迹或切换相机模型时，需要重新确定图像与几何的一致性。

历史对照构建请看 [11 月 30 日曝光基线](docs/validation.md#复核-2026-11-30-曝光基线)。该选项使用独立构建目录，不会改动默认回放设置。
