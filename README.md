# LPLI-SLAM

用相机点线、激光雷达和 IMU 估计运动轨迹。运行时可以查看带灰度的全量点云，采集结束后可以独立建立物体地图或训练神经辐射场。四个模块可以分开运行。

**LPLI-SLAM** estimates motion from LiDAR, point and line features, and IMU measurements. It supports online grayscale point clouds, offline object mapping and LiDAR-guided NeRF. [Watch the LAB replay](docs/demo/lab-survey-2.mp4) · [Quick start](docs/quickstart.md) · [Research license](LICENSE)

[![LAB Survey 2 · 点击查看在线点云地图、相机同视角对照和最终轨迹](docs/demo/lab-survey-2.jpg)](docs/demo/lab-survey-2.mp4)

**LAB Survey 2**　[视频 · 25.75 秒](docs/demo/lab-survey-2.mp4) · [演示说明与署名](docs/demo/README.md) · [用公开数据跑定位和在线建图](docs/lab.md)

图和视频来自 Hilti SLAM Challenge 2021，Helmberger 等，2022。LPLI-SLAM 改编，按 [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) 分享。运动段约 7.2 倍速。下载仓库后双击 `docs/demo/index.html`，可直接跳到第 684 扫的相机对照。

## 定位精度

下表均为三维位置 **ATE RMSE（cm，越低越好）**。每条轨迹在表中指定的时段内只做一次全刚体对齐 SE(3)，尺度固定为 1。LAB 和 Oxford 05 使用 2026 年 12 月 29 日的本地回放，其他场景使用 12 月 25 日的记录。[评测方法、各段结果与复核命令](docs/results.md#定位精度与方法对比)

### LPLI-SLAM 全程回放

| 序列 | 评分时刻数 | 前端 | 在线输出 | 最终回修 | 回环提交数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hilti LAB Survey 2 | 1,353 | 1.705 | 1.705 | 1.705 | 0 |
| Oxford Christ Church 05 | 3,956 | 19.579 | 18.926 | 9.690 | 1 |

**在线输出**只用当时已有的回环修正。**最终回修**在回放结束后用最终位姿图修正历史轨迹。Oxford 实时输出的误差是 **18.926 cm**，最终地图对应的轨迹误差是 **9.690 cm**。

### 与其他 SLAM 和里程计对比

每行使用相同的曝光时刻、参考测点和真值。LPLI-SLAM 取回环前的前端输出。LVI 使用激光、相机和 IMU，LIO 只使用激光和 IMU。各方法使用本地适配版本，传感器输入、参数和回放调度有差异。粗体表示该行最低误差，横线表示缺少可配对的结果。

| 序列 | 评分时刻数 | LPLI-SLAM | FAST-LIVO2 · LVI | FAST-LIVO2 · LIO | FAST-LIO2 本地改版 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hilti LAB Survey 2 | 1,353 | **1.705** | — | 4.358 | 2.328 |
| Oxford Christ Church 05 | 3,956 | 19.579 | **13.136** | 16.803 | — |
| Hilti UZH Tracking Area Run 2 | 891 | **17.638** | — | 19.937 | — |
| TIERS Indoor02 · 7.69 Hz | 321 | 10.592 | — | **7.768** | — |

**LAB 点线视觉对照**　PL-VIO 和 PL-VINS 使用单目相机与 IMU。两者都有中断，因此按五种方法连续有效的时长选取最长共同片段（99.205 秒），在该段重新对齐。此处的 993 个时刻只覆盖 LAB 的一部分。

| 评分时刻数 | LPLI-SLAM 前端 | FAST-LIO2 本地改版 | FAST-LIVO2 · LIO | PL-VIO | PL-VINS |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 993 | **1.277** | 2.224 | 4.603 | 6.986 | 29.438 |

[更多实测](docs/results.md#其他序列与覆盖范围)包括 Oxford Christ Church 03 同一片段的两次 10 Hz 回放（1.041 / 1.054 cm）、NTU VIRAL EEE 03 有参考的部分（3.036 cm）及 Newer College 06 短片段（5.229 cm）。

### 轨迹对比与误差曲线

左图叠加前端轨迹（蓝色实线）与真值（黑色虚线），圆点和方块分别标记起点与终点。右上图展示 LPLI-SLAM 各阶段的三维位置误差，右下图对比同一时刻的前端与其他里程计。横轴从首个评分时刻开始计时。曲线保留全部评分点，图例中的数值为全程 RMSE（cm）。

**LAB Survey 2** · 1,353 个时刻。全程没有回环，前端、在线和最终轨迹重合。

[![LAB 俯视轨迹与逐时刻三维位置误差，LPLI-SLAM 全程 RMSE 为 1.705 cm，对比 FAST-LIO2 本地改版和 FAST-LIVO2 激光惯性模式](docs/figures/lab-survey-2.png)](docs/figures/lab-survey-2.png)

**Oxford Christ Church 05** · 3,956 个时刻。右上图竖虚线标出在线回环修正首次生效的时刻（728.79 秒）。三条轨迹分别用全程数据拟合刚体变换，因此回环前的蓝、橙误差曲线也会有差别。

[![Oxford 俯视轨迹与三维误差曲线，前端、在线和最终回修的 RMSE 分别为 19.579、18.926、9.690 cm，另与 FAST-LIVO2 两种模式对比](docs/figures/oxford-christ-church-05.png)](docs/figures/oxford-christ-church-05.png)

<details>
<summary>展开查看前端误差峰值前后两秒的 X、Y、Z 轨迹</summary>

沿用全程对齐结果，横轴零点为各序列前端三维误差最大的时刻。纵轴是各方向的位置（m），蓝点标出该时刻的前端估计。

**LAB** 在 112.61 秒达到峰值 6.52 cm，偏差主要在 X 和 Y 方向。

[![LAB 峰值前后，真值与各方法在 X、Y、Z 三个方向的位置](docs/figures/lab-survey-2-detail.png)](docs/figures/lab-survey-2-detail.png)

**Oxford** 在 751.99 秒达到峰值 45.19 cm，其中 Z 方向偏差为 43.82 cm。仅看俯视轨迹很难发现这部分高度误差。

[![Oxford 峰值前后，Z 方向曲线显示前端和最终回修的高度差异](docs/figures/oxford-christ-church-05-detail.png)](docs/figures/oxford-christ-church-05-detail.png)

</details>

[读图方法与数据署名](docs/results.md#轨迹图的读法与来源) · LAB 图改编自 Hilti SLAM Challenge 2021（[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)），Oxford 图改编自 Oxford Spires（[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)）。

## 下载后先跑一个例子

在 Ubuntu 22.04 x86_64 的仓库根目录执行。第一次安装需要访问 Python 软件源。已有依赖可跳过第一行。

```bash
sudo apt install build-essential cmake python3.10-venv libgl1 libglib2.0-0
bash tools/quickstart.sh --open
```

无桌面环境去掉 `--open`。脚本在仓库同级的 `lpli-demos/` 新建独立环境，使用带哈希校验的依赖。无需 ROS、GPU、模型权重、数据集或 API 密钥。自定义目录和离线安装见[快速指南](docs/quickstart.md)。

- 合成走廊测试回环候选检索。合成房间使用已知位姿，48 扫共 921,600 个点，通过在线模块生成可旋转点云、轨迹和 PLY。浏览器服务只在本机运行，Ctrl+C 结束。
- 另生成可离线打开的语义物体示例，并用房间预览图生成 NeRF 场景和采样预算。这个例子不跑真实定位，也不训练模型。真实定位从 [LAB 回放指南](docs/lab.md)开始。

## 模块

| 模块 | 输入和职责 | 输出 |
| --- | --- | --- |
| [LVI 定位](lvi/README.md) | 曝光同步回放、点线特征、去畸变、联合滤波，可选局部 BA 和 [回环](lvi/loop/README.md) | 原生后验、关键帧和独立图优化结果 |
| [实时在线建图](online-mapping/README.md) | 每扫去畸变点配对后验，先显示几何，再投影取灰度，依据回环结果从当前块向历史块逐步修正 | 本机浏览、录制回放、全量 PLY 与逐扫轨迹 |
| [离线语义建图](semantic-mapping/README.md) | 关键帧和激光，支持自动分割、双图语义标注和本地三维物体关联 | 物体地图、事件记录、离线查看与导出 |
| [离线高精度 NeRF 建图](nerf-mapping/README.md) | 同帧激光深度和空间引导，支持随机抽样或[逐像素遍历](nerf-mapping/docs/full-pixel.md)，可附加多相机曝光 | 灰度辐射场、留出评测、独立渲染和表面导出 |

## 先看策略和预算

[LAB 单目全像素方案](nerf-mapping/docs/full-pixel.md)使用 720 × 540 去畸变图。激光命中像素使用深度和灰度，未命中像素保留灰度监督。标准记录覆盖 1,353 张有后验的图像。使用全部 1,357 张还需补齐初始化阶段的观测和位姿。

下列命令从仓库根目录运行。只需 Python 3.10 标准库，不训练模型、不使用 GPU，也不生成场景文件。

```bash
python3 -B tools/check.py layout
(cd nerf-mapping && python3 -B -m nerf_mapping plan --frames 1353 --size 720 540)
```

## 从传感器回放到地图

1. 在 Linux 下按[定位构建说明](lvi/README.md)组装私有工作目录，准备 ROS 2 Humble、标定、曝光回放包和词典。仓库内标定仅为示例。单独运行定位时默认关闭局部 BA 和回环。
2. 资源紧张时可[分开运行定位和建图](online-mapping/README.md#资源有限时分两步运行)，先录制后验点云，再单独启动建图。需要同时看地图时，从仓库根目录用下方入口**替代单独定位命令**。启用回环，关闭局部 BA。支持 LAB 和 Oxford 两种回放，输出目录必须尚不存在。定位进程只发布数据，地图不写回滤波状态。

```bash
export ONLINE_PYTHON="$LVI_VENV/bin/python3"
bash online-mapping/run.sh lab "$BAG" "$VOCAB" "$LVI_WORK/live-lab"
```

3. [语义交接指南](docs/handoff.md)使用通过验收的定位输出，按整数纳秒匹配 LAB 原生关键帧、矫正图和曝光雷达。可按[自动流程](semantic-mapping/docs/automatic.md)串行运行本地 SAM、可选远程双图标注和本地建图，或按[标注输入指南](semantic-mapping/docs/encoders.md)提供已有数据。其他传感器见[几何接口](semantic-mapping/docs/geometry.md)。
4. [NeRF 训练](nerf-mapping/README.md)使用同一回放包和已完成的 `live-lab/cloud` 目录。默认让激光点和相机一起应用最终分块变换。额外图像需要自己的位姿和内参。训练、评估与实时系统分开运行。

## 先跑离线语义示例

从仓库根目录执行。参考环境为 Linux x86-64、glibc 2.28+、CPython 3.10。以下示例无需 ROS、GPU、模型或实景数据。依赖安装完成后可以离线运行。

```bash
umask 077
unset PYTHONPATH
export LVI_WORK="$(dirname "$(pwd -P)")/lvi-work"
export SEMANTIC_PYTHON="$LVI_WORK/semantic-python/bin/python"
mkdir -p "$LVI_WORK"
python3.10 -m venv "$LVI_WORK/semantic-python"
"$SEMANTIC_PYTHON" -m pip install --require-hashes --only-binary=:all: \
  -r semantic-mapping/requirements/build.txt -r semantic-mapping/requirements/linux-cp310.txt
"$SEMANTIC_PYTHON" tools/check.py semantic
(cd semantic-mapping && "$SEMANTIC_PYTHON" -m semantic_mapping demo --out "$LVI_WORK/demo")
```

检查会构建并安装临时 wheel，运行一个从合成 LVI 输出和微型 ROS 2 数据库到物体地图的测试。示例另生成一张三帧地图。打开 `$LVI_WORK/demo/index.html` 查看两个物体，`objects.ply` 可用点云软件打开。再次运行请选择新输出目录。

## 检查与复现

只核对像素覆盖、深度标志、留出划分与末批时，可用装有 NumPy 和 OpenCV 的环境运行 `python3 -B tools/check.py nerf-plan`。常规 `nerf` 或全部模块检查还会训练小型合成模型。

在仓库根目录运行。按各模块说明安装独立环境，避免版本冲突。在线建图需要 C++17 编译器、NumPy、SciPy 和 OpenCV。以下命令使用当前设定的私有环境。

```bash
export LVI_PYTHON="$LVI_VENV/bin/python3"
export ONLINE_PYTHON="$LVI_PYTHON"
export SEMANTIC_PYTHON="$LVI_WORK/semantic-python/bin/python"
export NERF_PYTHON="$LVI_WORK/nerf-python/bin/python"
python3 -B tools/check.py
```

可单独选择 `layout`、`lvi`、`online`、`semantic`、`nerf-plan`、`nerf`。见[自动检查](.github/workflows/checks.yml)、[定位验收](lvi/docs/validation.md)和[实测记录](docs/results.md)。常规检查用合成样例，完整 ROS 前端构建和实景回放另行执行。

## 许可和数据

本仓库以源码形式供研究使用。**独立自研部分仅授权非商业研究**，许可允许在该范围内修改、复现实验并按原条件分享，商业用途需另获授权。详见[研究许可](LICENSE)。不要对第三方代码、受其许可约束的修改或已获授权的旧副本附加这一限制。

各组件保留原许可，详见[第三方来源与许可](THIRD_PARTY.md)、[定位组件许可](lvi/LICENSE)及[贡献说明](CONTRIBUTING.md)。[LAB 演示](docs/demo/README.md)与[实测图表](docs/results.md#轨迹图的读法与来源)按各自的数据许可分享。原始数据包、词典、实测标定文件、训练权重和运行日志均未打包。
