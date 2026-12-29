# LPLI-SLAM · 回环

面向激光、视觉和惯性融合里程计的单向回环后端。当前回环基线包含常规检索、长走廊自适应时序补检、几何验证、独立确认和位姿图优化。

前端提供已提交的关键帧、局部位姿、图像特征和只读地图查询。回环只维护自己的图和全局输出。滤波状态、局部 BA、前端地图点、线和 ikd-tree 均由前端管理。

| 想做什么 | 从这里开始 | 需要外部前端吗 |
| --- | --- | --- |
| 试跑六帧检索 | [合成走廊](examples/corridor.py) | 无需 |
| 验证一次完整回环 | [合成房间](examples/room.py) | 用本地套接字模拟前端 |
| 接入自己的数据 | [输入、输出和协议](docs/integration.md) | 需要符合协议的数据生产端 |
| 查验发布范围 | [验证记录](docs/verification.md) · [第三方来源](THIRD_PARTY.md) | 仅可选测试需要外部工程 |

## 快速开始

以下命令从**合并仓库根目录 `LPLI-SLAM/`** 依次执行。该目录包含 `lvi/` 和 `semantic-mapping/`。Python 样例仅在子 shell 中进入 `lvi/loop/`。所有环境和构建产物都放在仓库同级的 `lvi-work/`。完整前端与局部 BA 的构建和启动见[定位说明](../README.md)。

目标环境为 Linux、Python 3.10–3.12、CMake 3.20+ 和支持 C++17 的 GCC。Ubuntu 可用 `sudo apt install build-essential cmake python3-venv` 准备基础工具。

### 六帧检索

仅需 NumPy 和本地编译的核函数。无需 ROS、OpenCV、字典、网络模型或数据集。若已在[定位工作区](../README.md#工作目录)中自定义 `LVI_WORK`，保留原值并跳过第一行。

```bash
export LVI_WORK="$(dirname "$(pwd -P)")/lvi-work"
LOOP_PY="$LVI_WORK/loop-python/bin/python"
SEQ_BUILD="$LVI_WORK/loop-sequence"
mkdir -p "$LVI_WORK"
python3 -m venv "$LVI_WORK/loop-python"
"$LOOP_PY" -m pip install -r lvi/loop/requirements.txt
cmake -S lvi/loop -B "$SEQ_BUILD" -DPython3_EXECUTABLE="$LOOP_PY" -DLVI_BACKEND=OFF
cmake --build "$SEQ_BUILD" -j2
ctest --test-dir "$SEQ_BUILD" --output-on-failure
(cd lvi/loop && LVI_LIB_DIR="$SEQ_BUILD/lib" "$LOOP_PY" -B -m examples.corridor)
```

样例故意让墙面高度重复。参考运行中，72 个采样位置有 40 次提出额外候选。输出的 `last_pairs` 按查询、历史关键帧编号排列。这一步只验证检索行为，不计算召回率或回环边数。

### 完整后端

在同一终端沿用上面的回环虚拟环境，使用另一个构建目录。安装 Eigen3 和 OpenMP 开发环境，Ubuntu 上可用 `sudo apt install libeigen3-dev`，GCC 自带 OpenMP 支持。可另装 `libsuitesparse-dev` 启用 CHOLMOD。未找到 CHOLMOD 时一般稀疏图使用 SciPy，单回环链图保留专用求解器。

```bash
LOOP_BUILD="$LVI_WORK/loop-backend"
"$LOOP_PY" -m pip install -r lvi/loop/requirements-backend.txt
cmake -S lvi/loop -B "$LOOP_BUILD" -DLVI_BACKEND=ON -DPython3_EXECUTABLE="$LOOP_PY"
cmake --build "$LOOP_BUILD" -j2
ctest --test-dir "$LOOP_BUILD" --output-on-failure
(cd lvi/loop && LVI_LIB_DIR="$LOOP_BUILD/lib" "$LOOP_PY" -B -m examples.room)
```

合成房间中，9 张关键帧入库。第 5 帧与第 0 帧提供第一份证据，第 6 帧与第 1 帧独立确认，第 8 帧提交一条边。样例产生的观测表、图像和扫描都只存在于内存或临时目录。测试还会注销历史地图点，检查后端是否停止配准查树。

运行 Python 样例时，`LVI_LIB_DIR` 指向对应构建目录下的 `lib/`。CTest 自动指定该目录。后端依赖含 `line_descriptor` 的 OpenCV contrib，同一环境只安装一种提供 `cv2` 的包。回环示例的 `loop-python` 环境与完整定位的 `lvi-python` 环境分开使用。ROS 环境请参照[在线接入](docs/integration.md#ros-2-接入)。

## 检索与验证

| 阶段 | 常规路径 | 长走廊辅助路径 |
| --- | --- | --- |
| 数据 | 已提交的全部关键帧。固定分组控制主动查询，首次证据可触发下一帧确认 | 只在主动查询时按约 2 m 采样，超出量最多结转 1 m |
| 雷达 | 重力对齐的单帧 20 × 72 × 3 SC | 另算经典 20 × 60 高度 SC |
| 视觉与线 | ORB 词袋与双向等宽六关键帧线窗，20 × 72 × 4 方向投票 | 至多六个距离样本，20 × 72 × 6 三维线布局与方向，使用已有线段 |
| 选择 | 5 m 近邻优先，跟进待确认区域，按状态调度全局检索。各通道投票后分组、去重 | 走廊形状与持续歧义均通过后，SC 和线标准化分数各占一半，前后向路径分别以 0.9 衰减递推 |
| 预算 | 保留常规候选和独立邻域补查 | 常规验证无通过项时，最多额外检查一个不同的历史关键帧 |

**固定库对照与在线预算分开解释。** 离线对照固定经典 SC 前四，只比较第五名。在线辅助策略在自己的排序中避开经典 SC 前四，再由 [SingleLoop](lvi_loop/single_loop.py) 排除主路径已检查项、冷却期和非独立支持等情况。实际常规候选不被替换。候选、通过单对验证、独立确认和最终提交分别统计。

- [主线窗](lvi_loop/dual_six.py)与[辅助采样](lvi_loop/route_probe.py)各自维护历史。辅助线窗通过[方向编码](lvi_loop/seq_line_encoder.py)保留端点反转不变性。两种方向只取已到达的历史样本。历史窗口整体须与当前样本隔开超过 12 秒和 5 米，且与当前六帧不重叠。采样间隔超过 12 秒或 10 米会切段。
- [时序策略](lvi_loop/seq_policy.py)在至少 15 个合格历史样本下检查异地近分和弱峰。走廊形状与持续歧义各使用最近六次中的三次作为触发条件，补位要求两侧各至少三条有效线。设置 `LVI_SC_SEQUENCE=0` 仅关闭在线辅助分支。
- [历史 MP](lvi_loop/visual/world_mp.py)按提交边界解析替换链，去重、排除失效点。仅有效历史三维点参与 PnP 拟合。无 MP 的匹配可参与留出极线检验。先按词袋节点匹配，必要时全量复核。当前帧 MP 坐标在本帧检验后写入历史。
- 单向[配准器](lvi_loop/direct.py)仅接受通过留出和一致性检查的度量 PnP 初值。拟合阶段至多两轮更新对应关系，留出验证另行查树。拟合后冻结验证平面，图优化前后复用同一批支持。不同查询须提供互不重叠的证据，随后再观察两张关键帧择优。图检查或留出增益不通过时不提交。
- [在线节点](lvi_loop/sidecar.py)发布独立的 map 到 odom 修正和全局位姿。历史地图按[版本](lvi_loop/pose_map.py)切换，[读取器](lvi_loop/lazy_reader.py)按需变换几何。时序分数不能作为第二份证据或直接生成约束。

## 源码范围

`lvi_loop/` 为 Python 包，`native/` 为 C/C++ 核函数，`adapters/` 为可选的前端接入源码。默认构建不拉取任何第三方仓库。合并版在线生产端位于上一级 `src/`。实测标定、字典、实测数据和构建产物均在仓库外管理。

项目沿用分组件许可说明。公开分发前请阅读[第三方来源与发布检查](THIRD_PARTY.md)。
