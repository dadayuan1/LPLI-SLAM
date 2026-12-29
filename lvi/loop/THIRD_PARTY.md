# 代码来源与发布检查

本子目录整理自工程内的单向回环后端，保留几何验证与独立确认逻辑。独立自研部分适用[仓库研究许可](../../LICENSE)。适配器、补丁和其他衍生代码须按各自上游条款判断。下面的来源记录用于核查，不能代替作者授权。

## 工程内来源

| 文件 | 来源与整理方式 |
| --- | --- |
| `lvi_loop/`、`native/` 主体 | 工程内回环基线源码。改为包导入、CMake 构建和可选计时，保留在线参数。仅取回放工具的 JSON 与位姿序列化部分 |
| `native/equations.cpp`、`native/plane.hpp` | 单向配准方程及其依赖的五邻点平面拟合。只提取所需结构和拟合代码，未引入历史网格地图 |
| `native/chain.cpp`、`lvi_loop/loop_align.py` | 单回环链式求解器、参考体素质心和 Scan 数据结构 |
| `adapters/` | 工程的前端导出和消费接口。查树端只保留在线协议。MP 注销和词袋导出依赖定制前端 ABI |
| `tests/`、`examples/` | 从原有边界测试中提取无需私有数据的部分，增加合成走廊、房间、协议和对照测试 |

## 适配器与本地依赖

- `adapters/keyframe_bow.cpp`、`adapters/mp_commit.cpp` 和可选 `adapters/orb.cpp` 使用 ORB-SLAM3 的类型或符号。属于 ORB 衍生实现的部分沿用其 [GPL v3](../src/orb/LICENSE) 及文件头的选择。DBoW2 的来源、两个头文件增加的序列化支持和配套 BSD 通知见[定位清单](../THIRD_PARTY.md#dbow2-和-dutils)。词典另行准备。
- `adapters/tree_port.cpp`、`adapters/tree_port.hpp` 和 `adapters/ikd/` 为 FAST-LIO 和 ikd-Tree 的适配及修改，按 [GPL v2](../src/fast_lio/LICENSE) 提供。[组装清单](../sources.lock.json)固定 HKU 主线有许可的源文件。回环开关仅改变端口和候选处理，不切换树版本。
- 计算和运行依赖包括 NumPy、SciPy、OpenCV 与 contrib、Eigen、OpenMP、可选 SuiteSparse/CHOLMOD、PCL 和 ROS 2。ELSED 的代码与[许可](../src/guide/elsed/LICENSE)位于视觉侧。外部运行库不随源码分发。
- 参阅[进程接口](../../docs/wire.md)和[完整组件许可](../LICENSE)。含下载依赖的组装目录与链接产物不属于本次 GitHub 源码包。
