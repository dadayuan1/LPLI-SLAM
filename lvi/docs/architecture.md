# 定位实现与重建接口

本页的代码路径以 `lvi/` 为根。回放从 `scripts/replay.sh` 进入 `scripts/session.sh`。准备阶段读取私有组装树中的 [config/default.yaml](../config/default.yaml) 和所选站点的 [传感器 JSON](../config/sensors/)。`scripts/prepare.py` 先将 `replay/common` 与 `replay/<site>` 的回放代码放到本次运行的 `launch/`，再生成供各组件读取的配置。FAST-LIO 依次加载 `base-dense.yaml`、`fast.yaml` 和命令行参数。

```mermaid
flowchart LR
  E[曝光事件] --> P[前一后验加真实 IMU 边界预测]
  I[IMU] --> P
  I --> D[初始化与扫描去畸变]
  L[曝光切包点云] --> D
  C[灰度图与内参] --> V[ORB 点和 ELSED 线]
  P --> V
  D --> S[点面匹配与权重]
  D --> Q[三帧投影深度]
  Q --> V
  V --> G[同一地图和时刻的观测]
  G --> F[迭代误差状态滤波]
  S --> F
  F --> M[局部地图]
  M --> S
  F --> O[原生后验]
  O --> P
  O -->|显式开启| A[异步窗口 BA]
  V --> A
  A --> B[有界位置输出]
  B -->|启用 BA 时| H[单向回环]
  O -->|默认图节点| H
  M -->|只读五邻点查询| H
  V -->|词袋和已提交观测| H
  O -->|原生扫描锚点| H
  H --> T[独立全局位姿与地图]
  O --> R[按曝光导出相机轨迹]
```

所有站点默认跳过局部 BA。回环后端默认按曝光表取原生里程计，过滤两次曝光之间的额外雷达后验。深度服务、预览和图像线程可以异步完成，唯一写滤波器和提交局部地图的主体是雷达处理线程。

## 输入契约

| 话题 | 类型 | 约定 |
|---|---|---|
| /hilti/image | sensor_msgs/msg/Image | 已校正 mono8 或 8UC1，曝光时间与数据库时间相同 |
| /alphasense/imu | sensor_msgs/msg/Imu | 与机体轴一致，角速度 rad/s，原始加速度按状态的 accel_scale 缩放，时间严格递增 |
| /livox/exposure_lidar | livox_ros_driver2/msg/CustomMsg | timebase 为段首纳秒，点 offset_time 相对段首，消息头和库时间取段尾，每次曝光必须有同时间戳的包 |
| /hik_camera/exposure | lvi_interfaces/msg/ExposureEvent | 回放按图像时间构造，frame_number 从 1 递增，独立于图像处理是否完成 |
| /hilti/info | sensor_msgs/msg/CameraInfo | info.py 以 transient-local 发布，来自 cam0 内参和分辨率，畸变置零 |

前三项存放于同一 ROS 2 SQLite3 数据库，按 CDR 反序列化。后两项由运行时生成。prepare.py 检查话题类型、所有曝光与扫描索引、首幅图和首个同刻雷达包、所需 IMU 全段及末帧之后的首个真实样本。后续图像和点云不逐帧做离线内容校验。不能把未校正图像或任意 Livox 原包直接改名使用。stamps.txt 首行是首包 timebase，随后每行是一次曝光。raw 从 1 开始，第 23 行对应 raw 22 的启动边界。LAB 和 UZH 原模板的首个哨兵比实包 timebase 早 1024 ns，本版取包内整数值。

**实机边界**　原 hik_camera_ros2/src/hikrobot_camera.cpp 468–474 行及 hik_camera_node.cpp 124、261、299 行处理 ExposureStart。时钟锁存把设备 tick 映射至主机，超过 2 ms 的采样区间、过旧校准（2.5 s）、过大不确定度（1.5 ms）或多候选事件会令映射失效。原 livox_ros_driver2/src/lddc.cpp 240–270 行保留 3 ms 重排余量，相邻曝光形成左闭右开区间，超过 200 ms 或空包会跳过。公开树不含实机驱动和驱动时钟测试。原 hardware_backend.sh 只启动 FAST-LIO 后端，仍需驱动、相机信息、视觉组件和实机外参。未经实机联调，回放参数不可直接当作 MID-360 的实机参数。

## 默认算法和运行配置

四个站点共用一份 `config/default.yaml`。组装时导入设备参数。回放时由 [settings.py](../scripts/settings.py) 生成以下七份配置，[prepare.py](../scripts/prepare.py) 再补入本次回放的路径和额外扫描时刻。核对历史结果时应读取对应运行的 `launch/` 和 `manifest.json`，避免把新默认值套用到旧记录。

| 运行时文件 | 主要来源 | 用途 |
|---|---|---|
| `base-dense.yaml` | `base`、激光规格、IMU 噪声和机体外参 | 预处理、扫描匹配、地图和联合等待 |
| `fast.yaml` | `fast`、相机内外参和本次扫描时间表 | 雷达观测方差、联合视觉投影和纯激光扫标记 |
| `guide.yaml` | `guide`、传感器外参和本机词典路径 | 视觉引导、点线观测和深度查询 |
| `camera.yaml` | `camera` 和校正后的相机参数 | ORB 配置、针孔内参、宽高与帧率 |
| `calib_3_cam0-1-camchain-imucam.yaml` | 相机内参和宽高 | 提供 cam0 的相机信息 |
| `calibration.json` | 传感器 JSON 的 `calibration` | 提供米制外参、投影参数及 IMU 标定 |
| `profile.json` | `profile` 和站点输入约束 | 播放时钟、观测权重及局部 BA 默认设置 |

实际运行开关以 `manifest.json` 为准。`session.sh` 从中读取 `visual_point_weight` 和 `visual_line_weight`，分别传给 `LVI_CONST_POINT` 和 `LVI_CONST_LINE`。

## 站点差异和标定

站点名决定使用哪套传感器参数和回放接口。表中宽高、帧率和线数来自公开示例，实测时须与输入包一致。常规回放统一使用下文的滤波、线特征及深度阈值。

| 站点 | 校正图像 | 激光线数 | 输入与运行约束 |
|---|---|---:|---|
| `lab` | 720 × 540，10 Hz | 64 | 传感器节拍，串行限流，可选局部 BA |
| `uzh` | 720 × 540，10 Hz | 64 | ADIS，事件、图像、雷达和 IMU 四路定时，保留批量 IMU，可选局部 BA |
| `oxford` | 720 × 540，5 Hz | 64 | 支持相邻曝光之间的额外雷达包，可选局部 BA |
| `indoor02` | 960 × 540，15 Hz | 128 | 保留 OS0 边界 IMU、设备时钟、原生离散噪声和 snapshot，关闭局部 BA |

UZH 在原始转换时已处理 ADIS 轴系和杆臂，回放不重复补偿。常规 UZH 不再加载 `stable_*` 算法插件。Indoor02 输入转换用一次拟合与第 10 百分位残差估计时钟关系，校正到设备时间并去畸变。LAB、UZH 和 Oxford 以连续噪声模式运行。实测时分别核对原生滤波与 BA 使用的 IMU 噪声。输入须完成时间校正，示例中的时间偏移为零。

约定 T_AB 把 B 系坐标变换至 A 系。W 是 camera_init 局部世界，B 是 IMU 机体，L 是雷达，C 是校正后相机。T_BL 为雷达到机体，T_CL 为雷达到相机，故 T_BC · T_CL = T_BL。外参在线估计关闭。scripts/settings.py 校验旋转正交性、行列式、齐次末行、变换链、相机和雷达各份参数。内参直接用像素，平移用米，时间用 int64 纳秒。保存浮点秒再还原可能损失百纳秒。

## 同一曝光的联合等待

四个常规站点均开启雷达提前准备，`lvi_joint.wait_ms` 为 40。该值限制可选的等候时间。传感器时间戳决定是否属于同一帧，单调时钟决定有没有超时。

- 视觉就绪指滤波端收到同曝光的点线观测包。点线合包策略见下文。雷达就绪指 IMU 传播、去畸变和首轮点面匹配已经完成。
- 两路齐备后，在定位线程首次可执行的调度中直接更新。视觉先到时缓存原包，雷达一旦就绪就使用它，不再开始第二轮等待。曝光回放每帧只有一个后验，不以纯视觉提前提交或跳过必要的 IMU 传播和雷达处理。
- 雷达先到时，视觉在 40 ms 边界或之前到达即可参与联合更新。超过期限时用已有激光和 IMU 更新，迟到视觉不回写。线程调度和滤波计算本身也需要时间，40 ms 不是端到端延迟上限。
- 视觉尚未完成初始化时不等。回放准备阶段按整数纳秒对激光和图像时间表求差，把额外雷达包写入本次的 `lvi_joint.lidar_only_ns`。这些扫描不等待图像。视觉回调暂未到达的正常曝光不会被判为纯雷达。
- 可用 `replay/lvi_lidar_preparation.csv`、`replay/lvi_v9c2c4_interleave.csv` 和 `replay/lvi_joint_profile.csv` 核对首轮准备、视觉接收与更新时刻。是否实际使用点线残差以 `replay/residual_sources.csv` 为准。视觉到达后仍要通过原有几何和状态门控。

## 初始化、传播与曝光预测

1. src/fast_lio/src/laserMapping.cpp 的同步逻辑收集覆盖扫描末端的 IMU，对边界进行插值。IMU_Processing.hpp 的 IMU_init 统计初始陀螺和加速度均值，设初始陀螺偏置、反向重力、加速度尺度和协方差。初始化计数超过 10 后结束，首个有效点集建树。该方法依赖初段运动足够小，未实现完整静止判定或全局绝对航向初始化。
2. 滤波状态见 include/use-ikfom.hpp。23 维误差依次是世界位置 3、机体右旋扰动 3、雷达外参旋转和位移各 3、世界速度 3、陀螺和加速度偏置各 3、重力球面切空间 2。IMU 对相邻样本取平均并按实际 dt 传播。噪声注入为 (dt Fw) Q (dt Fw)ᵀ，连续模式在 IKFoM 内对过程噪声矩阵采用 1/(200 dt) 缩放。按点时间排序，使用积分姿态序列逆向补偿到段尾，preprocess.cpp 的 curvature 临时存相对毫秒。
3. 只有连续递增的曝光事件登记预测。锚点在上次曝光减 2 μs 之后且比目标早至少约 2 μs，允许选用期间更新的雷达后验。必须看到严格晚于目标的真实 IMU。src/fast_lio/src/lvi_v9c2c3_predictor.hpp 使用 800 样本缓存、500 ms 最大时域、边界插值和半步旋转。任何跨越的原始间隔超过 25 ms 就拒绝该次预览，输入账本另有 30 ms 检查。预览 /lvi/prediction/odom_c2c3 不提交地图，不替代滤波后验。曝光预测失败仍可能得到完整雷达后验。

## 点、线、深度与关键帧

- src/guide/lidar_guided_orb_node.cpp 与 src/owner/TrackingPolicy.cc 用预览加速匹配。ORB 每帧目标 1000 点，8 层、尺度 1.2，FAST 阈值 15/10。src/guide/line_frontend.cpp 使用 ELSED 与 256 位 LBD，默认 Hamming 上限 50，几何关联再筛选。四站点梯度阈值均为 70，验证角 0.08 rad，关键帧新建线段的最小长度为 35 px。
- /lvi/query_dense_depth 查询最近三帧雷达投影。扫描变换到目标时刻，投影取近深度，借助 src/transport 的共享内存传递。src/orb/include/LviGuidedDepth.h 仅对 ORB 区域做局部引导补全，半径 4 px、至少 3 个支持点。四种输入共用 `profile.initial_depth_span_m`。仅在视觉初始化阶段，由 `src/hooks/initial_span_hook.cc` 对比当前曝光时间和 raw 22 的启动边界。前 22 帧允许的局部深度跨度为 5 cm，若还没初始化，从第 23 帧起放宽到 10 cm。已经完成初始化的跟踪不受此项影响。关键帧创建走 src/owner/TrackingPolicy.cc 411–412 行，优先包含 src/owner/include/LviGuidedDepth.h，实际跨度为 **35 cm**。LVI_SINGLE_SCAN_DEPTH 打开的是该查询路径，实际使用帧数由 LVI_DEPTH_SCAN_COUNT=3 决定。
- VisualFrames.h 以整型时间和地图身份合并点线结果，初始期限 150 ms，分支就绪后收紧。按地标身份去重，优先保留成熟观测，按比例从单次观测补足目标 100。目标不构成成熟观测总数的硬上限。
- 默认关键帧周期 0.5 s，启动 0.25 s，提前最短 0.2 s，重试 0.1 s。点支持足够或至少 8 条已确认线覆盖 3 个网格和 2 个方向才具备提交支持。新点、首帧线、普通线预算为 180、60、50。PointSeedProfile.cc、LocalMappingLines.cc 和 JointMap.cc 维护出生、复用、合并别名、淘汰和提交标记。
- watch.py 只统计有本地跟踪且至少 10 个雷达来源、投影关联类型 4 的点。同一 map_id 和 map_change_index 累计通过两次后，原子设置期望地图和世界系准入参数。UZH 还要等后验到达。这是身份和支持数检查，无法独立证明外参正确。

## 前端并行处理

- 常规回放复用独立的 IMU 订阅。预览接收后按到达顺序把原消息交给队列，滤波线程批量取出并执行原来的时间校正和边界插值。视觉回调只登记观测和到达时刻。曝光点云和定时器在同一个互斥回调组运行，只有它们能启动滤波。空闲时新点云可立即触发同步检查，若 IMU 尚未覆盖曝光末端，定时器继续检查。
- 曝光点云的 CDR1 小端布局满足校验时直接读取，其他编码交给 ROS。关闭特征提取时预处理直接填充输出。去畸变保留原始输入，用副本操作。严格递增的点时刻跳过排序，重复时刻仍按原顺序规则排序。至少 4096 点时可拆成三个互不重叠的区间，并行执行同一套反向传播补偿。
- 首轮匹配限制线程数给点线跟踪留出资源。后续迭代最多使用 5 个线程，两阶段均受可用逻辑处理器数量的一半约束。每次动态分配 32 个点，结果按原索引汇总。匹配抽样率、噪声、滤波迭代上限和联合等待参数都由原配置决定。
- 关键帧的词袋计算与等待同版线包重叠。支持的词典同时遍历最多 16 个描述子，保留原词权、等距选择与特征顺序。线地标反向索引随合并、淘汰和地图重载更新。稠密深度投影按像素位图升序输出，服务仍只读已提交的地图。

## 联合滤波和地图

预处理盲区为 0.5 m，`point_filter_num` 为 1。`src/fast_lio/src/laserMapping.cpp` 在去畸变后的匹配支路按 `mapping.match_point_stride = 5` 每 5 点取 1 点，再用 0.50 m 扫描体素降采样。在线建图的全量点云接口从匹配抽样前的去畸变缓存读取。ikd-Tree 查询局部近邻，通过距离、平面拟合与分数门限后生成点到平面残差。距离 r、单位射线与法向点积 c、邻域到平面距离 d 对应以下相对定权。

```text
precision_i = 1 / (0.001 + 0.05² c² + sin²(0.02°) r² (1−c²) + mean(d²))
w_i = N precision_i / sum(precision)
H_i, residual_i  同乘 sqrt(w_i)
```

每次线性化都重新归一，有效点权重和等于 N。共同雷达方差 0.00025。视觉观测通过地图、时间（联合路径容差 512 ns）、IMU、有限值和几何检查后进入 include/lvi_visual_eskf.hpp 与 lvi_joint_visual.hpp。点用二维重投影，线用两个图像端点到投影线的有符号距离。以 S=HPHᵀ+R 做 NIS 5.991 门限和半径 1.5 的 Huber 降权，Cholesky 白化后，点和线各采用 96 倍信息权。每条观测追加两行到雷达的 12 列直接观测雅可比，由 IKFoM 更新完整误差状态。初次线性化后最多再线性化 3 次，可提前结束。迟到观测不回写新状态。

地图提交前检查有限性、协方差最小特征值、位置步长 0.5 m、旋转矩阵差范数 0.3 和外参差 1e-9，异常回滚并停止。旋转矩阵范数没有弧度单位。map_incremental 使用 0.10 m 地图体素和 1000 m 边长局部立方体，随运动裁剪。/Odometry 和 TF 发布 camera_init 到 body，/cloud_registered 提供世界系点云，回环时同时启用 /cloud_registered_body。默认不保存 PCD。

## 异步优化及回环

显式传入 `--local-ba on` 时，`replay/common/worker.py` 与站点覆盖版从 raw 22 后符合条件的关键帧按步长 2 调度。用于 BA 参考图的点云采样步长 `joint_ba.point_stride` 也为 2，与前端雷达匹配步长 5 分开设置。snapshot.py 要求点和线均提交，通过 ready 标记给出的字节上限截取完整行，附首个晚于关键帧的真实 IMU，切换 current 后通知常驻 Ceres 进程。src/ba/main.cpp、RadarWindow.cpp 和 Marginalization.hpp 处理点线、深度、IMU 和雷达约束，10 帧窗口、主求解共享 6 次迭代预算、深度权 0.25、雷达体素 0.55 m、标准差 0.065 m，位置和姿态锚点 0.025 m 与 0.006 rad。验算与协方差阶段另计。该雷达窗口使用固定边界，worker 未传 --marginalize。环境中的边缘化标记没有开启求解器的可选先验传递。

雷达参考图、留出轨迹、单目杆臂估计和惯性一致性依次影响候选修正。相关代码在 scan_graph.py、track_vote.py、live_lever.py、fold_gate.py、inertial_publication.py 和 guarded_runtime.py。四倍门控及惯性 95% 条件会拒绝候选，寿命随来源间隔中位数调整，输出相对原生位置最多偏离 0.08 m，姿态沿用原生值。求解器接受不等于发布了该修正。默认 feedback=false，修正不写回 ESIKF。

[回环进程](../loop/lvi_loop/sidecar.py)读取关键帧 BoW、线描述子、前端扫描和位姿，执行常规检索、走廊补检、几何复核、独立确认和图优化。详见[接入说明](loop.md)。history_mask=0 禁止历史地图反馈。/lvi/loop/map_pose、/lvi/loop/guarded_map_pose 和 /lvi/loop/map_to_odom 是独立产品，最后一项来自普通校正。两路沿用同一套图复核结果，当前版本提交后同步更新。保守输出不能作为另一次独立验证。停止时等待后台任务排空，run.json 记录提交、丢弃和更新数。

## 轨迹和三维重建接口

| 文件 | 含义及使用限制 |
|---|---|
| data/states.csv、state_metadata.csv、state_schema.json | 发布前原生机体后验、23×23 协方差、真实外参和噪声。当前帧地图可能尚未提交。状态协方差不含地图交叉项 |
| native_states.csv | 按图像 raw 索引的原生机体轨迹，Oxford 中间包可能在 states.csv 多出后验 |
| realtime_states.csv、joint_timing.csv | 启用 BA 时的实时位置产品和候选决策。不要把原生协方差当作校正后协方差 |
| data/keyframes.csv、keyframe_ready.csv | 前端 GetPoseInverse 导出的 T_WC、内参和提交边界。主键应包含 map_id 和 kf_id |
| data/point_observations.csv、line_observations.csv、各自 depths 和 aliases | 点线观测与深度、合并关系。引用时限定当时的快照，避免引入未来别名 |
| loop/online_poses.csv、guarded_poses.csv、final_nodes.npy | 在线全局、保守在线和最终图节点，使用前核实参考系和版本 |

scripts/export_trajectory.py 对每个关键帧在原生状态中按 ±2000 ns 唯一匹配，计算 **T_WC = T_WB · T_BC**。输出 stamp_ns 是原生状态时间，kf_stamp_ns 保留前端舍入时间。后续列为 map_id、kf_id、世界系相机中心 tx/ty/tz、相机到世界的 qx/qy/qz/qw 和 fx/fy/cx/cy。重建若需相机外参矩阵 T_CW，先求逆。重复、漏配、多解或内参不符时拒绝导出。

将最近扫描投影到相机时，先按曝光和关键帧索引配对。逐点世界坐标为 T_WB(t) · T_BL · p_L，转至目标相机再取正深度和视野内像素，旋转在 SO(3) 插值、平移线性插值。LAB 历史掩码中的 (719−u, 539−v) 只适用于该 180° 旋转预处理。导出器不旋转图像，不读取掩码。若融合全局图，所有扫描和相机须一致变换到同一地图版本。重复利用视觉因子时，不能将含相同观测的逐帧后验再视为独立先验。
