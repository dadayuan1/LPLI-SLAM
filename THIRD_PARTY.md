# 第三方来源与分发范围

本仓库按组件保留来源和许可记录。请从[许可索引](LICENSE)进入各目录，保留文件头、版权通知、许可及修改说明。下表记录源码和实际接口，独立进程的边界本身不能确定授权范围。

| 模块 | 运行依赖与来源 |
| --- | --- |
| [LVI 定位](lvi/THIRD_PARTY.md) | ORB-SLAM3、FAST-LIO ROS 2、ELSED、Livox 消息、g2o、Sophus、IKFoM 等。上游对照见[逐文件记录](lvi/docs/upstream.json)，外部组装清单见[来源锁](lvi/sources.lock.json)。定位内的 [回环后端](lvi/loop/THIRD_PARTY.md)另列回环检索、几何验证、位姿图及树适配接口。 |
| [实时在线建图](online-mapping/README.md) | 独立 Python 进程读取 LVI 共享环、相机数据和回环位姿表。使用 Python 标准库、NumPy、SciPy、OpenCV、C++17 编译器及浏览器原生接口。读取端 [ring.cpp](online-mapping/ring.cpp) 独立实现[数据协议](docs/wire.md)，只使用 C++ 标准头。运行时本地编译点云、上色和绘制代码，编译产物不打包。 |
| [离线语义建图](semantic-mapping/THIRD_PARTY.md) | 基于实例掩膜、文字和激光点融合物体地图。依赖 NumPy、SciPy、OpenCV，选用本地文本编码器时另需模型和相应 Python 包。本版独立自研代码适用[非商业研究许可](semantic-mapping/LICENSE)。保留 [NOTICE](semantic-mapping/NOTICE) 和先前副本已获的权利。 |
| [离线 NeRF 建图](nerf-mapping/THIRD_PARTY.md) | NumPy 和 OpenCV 读取原图与激光几何。训练、体渲染和三维导出使用 PyTorch。模型、占据先验、训练集和依赖二进制文件均由使用者在本地生成或安装。版本见[环境清单](nerf-mapping/requirements.txt)。 |

## 共用依赖与检查环境

- [公共交接工具](tools/export_semantic_inputs.py)通过本地子进程调用 LVI 位姿导出器。在线地图、语义数据交接和 NeRF 的同步原图导入复用 ROS 2 Image 的 CDR 消息读取逻辑。手工准备图片时可以独立运行离线模块。
- 在线及语义建图的参考环境共用 [CPython 3.10 科学计算包清单](semantic-mapping/requirements/linux-cp310.txt)。NumPy 和 SciPy 主项目使用 BSD-3-Clause。OpenCV 4.13 主库为 Apache-2.0，Python 打包代码为 MIT，随轮子安装的其他组件需查看对应发行物中的通知。详细版本和上游链接见[依赖记录](semantic-mapping/THIRD_PARTY.md)。
- [CI 工作流](.github/workflows/checks.yml)将 actions/checkout 与 actions/setup-python 固定到完整提交。科学计算与语义构建轮子校验 SHA-256。NeRF 合成检查另从 PyTorch CPU 索引安装受版本约束的 torch。该步骤、其传递依赖和系统包未使用同一套文件哈希锁。PyTorch 主项目为 BSD-3-Clause，CPU 和 CUDA 发行物各有附加通知。

## 演示与本地转换

- [LAB 视频和预览图](docs/demo/README.md)是 Hilti SLAM Challenge 2021 的改编，按 CC BY-NC-SA 3.0 分享。两份媒体均固定路径和 SHA-256。独立生成的合成示例与 LAB 无关。
- [定位轨迹与误差图](docs/results.md#轨迹图的读法与来源)按数据来源分别授权。两张 LAB 图遵循 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)，两张 Oxford Spires 图遵循 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。四张 PNG 均固定路径和 SHA-256。
- [LAB 转换器](lvi/scripts/prepare_lab.py)在本地调用 [rosbags 0.11.2](https://pypi.org/project/rosbags/0.11.2/) 和系统 Python 科学计算库，提供独立的[转换环境清单](lvi/requirements-lab.txt)。这些库不随包提供。转换依赖按版本安装，未像合成房间示例那样锁定全部轮子哈希。

## 排除的资料

- 组装工具单独获取并校验 19 个文件，包括两套上游许可。ikd-Tree 源自配有 GPL v2 的 HKU 主线提交。DBoW2 和 DUtils 配套取用 ORB-SLAM2 的 BSD 三条款文本，两个 Boost 头来自 ORB-SLAM3。见[逐项来源依据](lvi/THIRD_PARTY.md)。
- 语义模块提供独立进程调用本地 Meta SAM 2.1 Hiera Large 和可选 Codex CLI 的代码。第三方包、权重和服务凭据均不随仓库分发。自动分割与图像传输另见[使用范围](semantic-mapping/THIRD_PARTY.md)。
- 原始数据包、词典、实测标定文件、原图文件、标注、地图数据、运行日志、相机位姿及训练权重留在仓库外。测试仅生成合成输入。LAB、Oxford 等数据的使用与衍生结果分发范围见[定位资料说明](lvi/THIRD_PARTY.md)和各数据发布方的条款。

## 本次分发对象

| 对象 | 适用范围 |
| --- | --- |
| 独立自研程序、说明和工具 | [非商业研究许可](LICENSE)。可在许可范围内研究、修改和分享。既有许可对旧副本的授权继续有效。 |
| FAST-LIO、ORB-SLAM3 及受相应许可覆盖的修改 | 按[定位许可索引](lvi/LICENSE)分别保留 GPL v2、GPL v3 及文件级声明。研究用途限制不叠加到这些代码。 |
| 原工程已标注 MIT 的 ROS 接口 | 独立保留 [MIT 通知](lvi/src/interfaces/LICENSE)。不会把调用者一并授权为 MIT。 |
| 本地安装的库、工具、模型和服务 | 使用者另行准备。语义模块可直接使用本地标注。若启用 SAM、外部标注或文本编码器，见[可选依赖条款与数据传输](semantic-mapping/THIRD_PARTY.md)。 |
| LAB 与 Oxford 评测图 | 见[四张评测图的来源与各自许可](docs/results.md#轨迹图的读法与来源)。 |
| 基于 LAB 改编的视频与截图 | 仅限[列出的两个文件](docs/demo/README.md)，按 CC BY-NC-SA 3.0 授权。 |

本次 GitHub 交付限于未组装源码及配套文档、两份演示媒体和四张评测图。请勿上传本地组装目录、词典、训练模型、实测配置、已链接程序或容器。二进制及组合分发需要另行评估 GPL 版本、ROS 依赖兼容性、对应源码和通知要求。源码与二进制的核对范围不同，见[定位分发说明](lvi/THIRD_PARTY.md#发行范围和核验)。

运行 `python3 -B tools/check.py layout` 核查仓库清单、许可文件、ROS 包声明、链接和媒体摘要。组装后再用 `python3 -B lvi/scripts/notices.py --assembled "$LVI_LOCAL"` 检查外部源码及许可。权利依据和文件完整性需要分别核实。
