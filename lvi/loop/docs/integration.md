# 接入约定

## 坐标和时间

`T_AB` 表示将 B 系的列向量变换到 A 系的 4 × 4 齐次矩阵。位移和点坐标以米计。CSV 中四元数按 `qx,qy,qz,qw`，时间戳为整数纳秒。B 是机体，C 是校正后相机，L 是雷达。下文的 `C_map_odom` 是图对局部位姿的左乘修正。

- 图节点默认使用原生里程计，启用局部 BA 时改用其发布的机体位姿。扫描和配准锚点取自同一时刻的原始 ESIKF 里程计。两者不能互换。图优化的世界位姿不作为原始地图查树锚点。
- 视觉校验使用有效历史地图点的世界坐标和对应历史相机位姿。回环测量 `Z` 从查询机体系映射到历史机体系。
- 单进程使用一个前端端口、一个后端和一个有序关键帧写线程。时间和关键帧 ID 严格递增。当前协议处理 `map_id=0`，切图时重新启动对应的处理链。

## Python 接口

**仅做走廊检索**时，持有一个 [CorridorProbe](../lvi_loop/route_probe.py)，按主动查询顺序调用 `probe.push(b, record, points)`。见[可运行样例](../examples/corridor.py)。

| 参数 | 内容 |
| --- | --- |
| `b` | `kid`、`stamp`、累计行程 `length`、机体转重力对齐系的 `scan.level[3,3]` |
| `record` | 与 b 相同的 ID、时间和行程，重力对齐系到局部里程计的旋转 `R[3,3]`、原点 `p[3]`，对齐后的线段 `xyz[N,2,3]` |
| `points` | 机体系单帧浮点坐标 `[M,3]`，沿用前端降采样结果 |
| 返回值 | `sampled` 表示采样，`active` 表示歧义策略放行，`candidate` 是历史关键帧 ID 或 None。SC 排序和 `seq` 等诊断字段使用采样序号 |

记录会被保留，应交付独立且后续不再修改的数组。辅助检索用采样序号递推，同一历史段内的相对位置须有意义。历史向后取帧仅在已到达的合格前缀内进行。

**接入完整后端**时，先准备提交表和清单。下面的调用顺序对应[合成房间](../examples/room.py)和 [ROS 2 节点](../lvi_loop/sidecar.py)。`trial`、`output` 为 Path，`output` 是新建的回环输出目录。图像提供器支持 `read(stamp_ns)` 和 `close()`。

```python
from lvi_loop import direct, single_loop

port = direct.bind(single_loop, T_BL, output)
loop = single_loop.SingleLoop(trial, T_BC, image_provider=images)
loop.graph.batch_enabled = True
try:
    for kid, stamp_ns, local_pose, K, depths, bow in committed:
        points = port.sample(stamp_ns)
        correction, event, pairs, job = loop.observe(
            kid, stamp_ns, local_pose, K, points, depths, orb=bow
        )
        # Publish correction @ local_pose on a separate output stream.
    final_event = loop.flush_selection()
    final_correction = loop.graph.map_from_odom()
finally:
    loop.visual.close()
    port.close()
```

`depths` 是 `[N,3]` 的 u、v、z 观测，允许空数组。`bow` 是 [Snapshot](../lvi_loop/visual/keyframe_bow.py)。空快照不会触发字典加载。关键帧图像为连续的单通道 uint8，直到该帧的线描述任务取得图像后方可释放。异步生产环境用 sidecar 的按水位读表与 LBD 任务队列。不要用缺失历史 MP 的扫描深度代替 PnP 训练点。

## ROS 2 接入

使用已安装 ROS 2 Humble 的系统 Python，需要 `rclpy`、`geometry_msgs`、`sensor_msgs`、`std_msgs`、NumPy、SciPy 和带 line_descriptor 的 OpenCV。先编译完整后端。可在初始化 ROS 环境的终端运行以下独立测试，无需启动真实传感器。

```bash
source /opt/ros/humble/setup.bash
python3 -m tests.ros_smoke
```

合并版使用[统一启动脚本](../../scripts/replay.sh)自动准备下列输入。独立接入时需自备符合以下协议的前端。上游原版 FAST-LIO 和 ORB-SLAM3 不直接产生全部输入。将 [manifest.json](../examples/manifest.json) 复制到试验目录，例如 `run/manifest.json`。清单的 `output` 相对进程工作目录解析，可指定外部绝对目录。前端先创建 `output/data/calibration.json`、词袋目录和树服务。每次启动使用新的输出目录，`output/loop` 由后端创建。

```bash
export LVI_FRONT_TREE_SOCKET="$PWD/run/tree.sock"
export LVI_BOW_BACKEND=native LVI_ORB_MATCH=hybrid LVI_PNP_ROTATION_PRIOR=adaptive
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset LVI_HISTORY_DIR LVI_BA_FEEDBACK_DIR
python3 -m lvi_loop.sidecar run
```

两端使用相同的套接字路径。清单中的 `loop` 配置要求 `history_mask=0`、前端词袋、批量图优化和历史位姿视图。配置中 `keyframe_cloud` 的三个字段兼容旧接口，回环后端仅用点云消息到达时间配对，实际点集来自套接字。示例中的数值不会再降采样。参考前端的扫描与地图分辨率分别为 0.5 m、0.1 m。

| 输入话题 | 消息 | 要求 |
| --- | --- | --- |
| `/hilti/image` | sensor_msgs/Image | 校正后 mono8 或 8UC1 |
| `/cloud_registered_body` | sensor_msgs/PointCloud2 | 已去畸变，时间与机体位姿配对 |
| `/Odometry` | nav_msgs/Odometry | 默认 `pose_source=native`，集成回放按 stamps.txt 过滤非曝光后验 |
| `/lvi/local_ba_pose` | geometry_msgs/PoseStamped | 仅 `pose_source=local_ba`，有序局部机体位姿 |

支持 ROS 2 标准话题重映射，例如追加 `--ros-args -r /hilti/image:=/camera/mono`。提交和扫描配对容差 2,000 ns，图像按匹配到的位姿时间戳精确索引。先等待 `output/loop/READY`，再开始传感器流。前端提交完最后一帧并发送完输入后，在另一终端执行 `touch run/output/loop/STOP`。查树端保持存活到后端排空队列、完成择优和归档。

### 提交表

`calibration.json` 提供 `intrinsics`（fx, fy, cx, cy 或 3 × 3 数组）、`T_BC`、`T_BL`（嵌套 4 × 4 数组）。以下 CSV 除注销表外含一行表头，以 LF 结束，数值列不含引号。列宽固定，未使用的列也需占位。完整可执行的合成写入器见 [initialize 和 commit](../examples/room.py)。

| 文件，相对 output/data | 列数 | 读取顺序或字段 |
| --- | ---: | --- |
| keyframes.csv | 14 | map_id、kf_id、stamp_ns、世界系相机平移三列、四元数四列、其余四列 |
| point_observations.csv | 10 | map_id、kf_id、point_id、u、v、sigma_px、世界 XYZ、前端原始 ORB 行号 |
| line_observations.csv | 14 | map_id、kf_id、line_id、u1、v1、u2、v2、sigma_px、两端点世界 XYZ |
| point_depths.csv | 10 | map_id、kf_id、point_id、z、其余六列 |
| line_depths.csv | 17 | map_id、kf_id、line_id、两端点相机 XYZ、sigma_m、其余七列 |
| point_aliases.csv、line_aliases.csv | 5 | map_id、原 ID、替换 ID、其余两列 |
| loop_retired_ids.csv | 可变 | 无表头。map_id、kf_id、stamp_ns、stage，后接本阶段注销的 MP ID。空批次也要写 |
| keyframe_ready.csv | 可变 | map_id、kf_id、stamp_ns、stage，以及上述七个数值表各自的 `表名_end` 字节偏移量，不带 .csv 后缀 |

每个关键帧各有一行 `point` 和 `line` 阶段记录。先刷写数据和本阶段注销行，再写对应 ready 行。偏移量包含表头且不能回退。第二阶段完成时，所有表的水位都应覆盖该帧。仅已提交的前缀可读。点和线 ID 为非负整数，MP 查找数组按 ID 增长，使用紧凑编号。

`output/native_states.csv` 提供 `raw,stamp_ns,px,py,pz,qx,qy,qz,qw`。如使用 `output/realtime_states.csv`，从开始就提供与原始流一一对应的 raw 和时间。自适应调度另可读 `data/states.csv` 的 P0_0 至 P5_5 以及 `replay/residual_sources.csv` 的 lidar_rows，两表首列均为 stamp_ns。缺失诊断时沿用原有调度降级逻辑。

### 词袋快照

在 `trial/control/kf_bow/<kf_id % 64>.bow` 原子替换二进制快照。按小端顺序，头部为六个 int64，依次为版本、map_id、kf_id、stamp_ns、特征数 n、词数 m。后接 n 个记录（2 个 float32 像素值和 32 字节描述子）、m 个词条（uint32 ID、uint32 保留位、float64 权重）。版本 2 追加 n 个 uint32 节点编号，缺失节点以 UINT32_MAX 表示。词 ID 严格递增，非空词袋权重和为 1。特征保持前端原始顺序，避免重复翻转。读取器会检查身份、长度和权重，过期槽位产生空快照。

### 只读树协议

[客户端](../lvi_loop/direct.py)与[服务端](../adapters/tree_port.cpp)使用本机 AF_UNIX 字节流。结构采用本机字节序、标准宽度、无额外填充。每轮请求头为 `=iiq`，回复头为 `=iiqqdd`，字段依次为状态、数量、地图版本、时间戳、等待毫秒、工作毫秒。

| 操作码 | 请求 | 成功响应头之后 |
| --- | --- | --- |
| 1 | 数量 0，指定扫描时间戳 | 16 个 float64 行主序原始机体位姿，随后 n × 3 个 float32 雷达坐标 |
| 4、5 | 数量 n，时间戳字段 0，追加 n × 3 个 float32 原始里程计世界点 | 四个 int64 统计值（复用数、块数、重试数、线程数），随后 n × 6 个 float32 |

操作 4 开始新查询，5 允许在同一地图版本下复用。每行平面为单位法向量三列、偏置、拟合均方误差、最近点距离平方。有效平面偏置为正，失效项偏置置零、距离平方置为正无穷。每批上限 50,000 点。状态 0 成功，扫描暂缺返回 -1，树查询失败返回 -2。

## 结果与归档

- `/lvi/loop/guarded_map_pose` 与 `/lvi/loop/map_pose` 发布 `C_map_odom @ T_odom_body`。`/lvi/loop/map_to_odom` 发布 TransformStamped，`/lvi/loop/accepted` 发布 JSON 字符串。此前已发出的位姿不会回填。
- `output/loop/` 下 `jobs.jsonl` 记录每帧，`pairs.jsonl` 记录候选检查，`fits.jsonl` 记录配准，`events.jsonl` 记录真正提交的边。统计提交数量应读取事件文件。
- `online_poses.csv`、`guarded_poses.csv` 是在线结果，`final_nodes.npy` 是最终关键帧图。检查 `run.json` 的丢帧和完成状态，并确认 `memory.json` 中 archive_error 为空。保留 `history/`、`scans/`、原始提交表和位姿流，才能按需恢复几何。
- 在上述示例目录中可运行 `python3 -m lvi_loop.lazy_reader run/output frame 10` 查询原始帧，或 `python3 -m lvi_loop.lazy_reader run/output --out run/scan.npz scan 0` 导出指定关键帧。数字需替换为实际存在的 ID。

## 可选编译项

所有外部路径通过 CMake 参数传入。以下选项用于已有前端的维护者，合成样例不使用这些目标。

| 选项 | 用途 |
| --- | --- |
| `-DLVI_AVX2=ON` | 为旧双向 1-NN 核启用 AVX2，默认提供标量等价路径。回环配准仍走前端查树 |
| `-DLVI_CHOLMOD=OFF` | 禁用可选的 CHOLMOD 目标，请用新构建目录 |
| `-DORB_SLAM3_ROOT=...` | 与 `-DLVI_BACKEND=ON` 一起使用。需要 ORBextractor.cc、头文件、已构建的 Thirdparty/DBoW2/lib 和 OpenCV 4 开发包。离线 DescriptorEngine 使用 `LVI_ORB_VOCAB` 指向 TF-IDF/L1 文本词典 |
| `-DLVI_TREE_INCLUDE=...` | 与 `-DLVI_BACKEND=ON` 一起使用。指定包含 ikd-Tree/ikd_Tree.h 的目录，需 PCL、pkg-config 和有 ScanBound、scan_five 接口的改版树，生成 tree_port 对象。再指定 `-DLVI_TREE_SOURCE=.../ikd_Tree.cpp` 启用真实树协议测试 |
| `-DLVI_MAPPING_INCLUDES="路径1;路径2"` | 编译 keyframe_bow 和 mp_commit。传入定制 ORB、相机模型、Sophus、视觉前端等头文件目录。要求 KeyFrame.h、MapPoint.h、LviKfTiming.h 等与宿主 ABI 完全相同。通过 `LVI_MAPPING_DEFINES` 和 `LVI_MAPPING_LIBS` 传入对应定义和库，默认支持库为 pangolin、GL、GLEW |

若在改版前端内集成树端，请在树存活期间调用 `loop_port::start` 和 `stop`，所有写树操作持有 `writing(stamp)` 返回的锁，提交后用 `publish` 提供扫描和行主序位姿。视觉导出器只适用于已提供对应回调与线程局部状态的宿主，通过 `LVI_KF_BOW_DIR` 和 `LVI_DEPTH_STAGE_DIR` 指向词袋与数据目录。也可按本文协议直接导出，不必使用 C++ 导出器。不要向不匹配的宿主加载这些库。

`LVI_PROBE_DIR` 默认未设置，设置后按线程记录耗时。CPU 亲和性 `LVI_LOOP_CPUS` 可选，按主机实际 CPU 编号设置。请将运行和计时目录放在发布文件之外。

### 回放时的关键帧图像完整性

回环进程保持传感器订阅。若关键帧已具备后验和扫描，图像等待超过 0.5 秒数据时间或正处于关停排空阶段，回放后端才按后验的整数纳秒从原始 `full.db3` 只读查询。仅接受该曝光唯一且消息头时间一致的灰度图像，不借相邻帧。重复、消息头不符或无效图像会报错。原包里也没有该帧时仍记录丢失，完整性检查失败。非回放输入没有此读取路径。

`loop/run.json` 的 `recovered_images` 列出从回放包取回的关键帧编号和曝光纳秒。校验器将其与回环任务逐项核对，报告取回数量。该处理仅在回环进程执行，不修改前端发布、定位估计或回环验收条件。
