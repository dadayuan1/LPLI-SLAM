# LPLI-SLAM · 物体级语义建图

A standalone offline 3D mapper for LiDAR, instance masks and paired text features. [License](LICENSE) · [Dependencies](THIRD_PARTY.md) · [Contributing](CONTRIBUTING.md)

把曝光同步的激光点、相机位姿、实例掩膜和中文描述融合成一张三维物体地图。每个 ID 保留历史视图、4 厘米体素及其首次、末次观测帧与观测次数。处理顺序固定，能回查每次新建、融合或暂缓的依据。

当前交付覆盖离线标注准备、部件合并、运动补偿、投影、点云筛选、跨帧关联、地图写入、离线浏览和 PLY 导出。可选择自动分割与语言模型标注，也可接入已有掩膜和标注。示例无需模型、ROS、实景数据或网络服务。

## 自动处理关键帧

[自动流程指南](docs/automatic.md)介绍 `python -m semantic_mapping auto`。该命令从 LAB 导出目录读取关键帧，依次完成本地 Meta SAM 2.1 Hiera Large 分割、90% 包含率去重、双图语言模型标注、部件合并、BGE 文本编码、激光投影、关联及 HTML 和 PLY 导出。支持分阶段运行和断点续跑。

`--stage segment` 只在本机分割。生成新语言模型标注需显式加 `--send-images`，会经本机 Codex CLI 将每帧的转正图和编号图发给模型服务。已有合格标注和本地模型时，后续建图可离线完成。

## 先运行三帧合成示例

以下命令在含 `pyproject.toml` 的语义包目录中执行。使用合并仓库时，先从仓库根目录进入 `semantic-mapping/`。参考环境为 Python 3.10、Linux x86-64 和 glibc 2.28 以上。已有兼容依赖时可直接运行测试和示例。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: --require-hashes -r requirements/linux-cp310.txt
python -m unittest discover -s tests -v
python -m semantic_mapping demo --out runs/demo
```

打开 `runs/demo/index.html`。两块板在第一帧分别建图，第二帧有一块缺失深度，第三帧再次看到。预期结果是 6 条观测、2 个 ID、3 次融合、1 次暂缓。`objects.ply` 可直接用点云软件查看。再次运行请换一个新的输出路径。

如需安装命令行工具，可以执行 `python -m pip install .`，安装后用 `semantic-mapping` 代替 `python -m semantic_mapping`。核心模块只依赖 NumPy、SciPy 和 OpenCV。其他平台可尝试 [参考版本](requirements-lab.txt)。掩膜格式与可选本地文本模型见 [输入指南](docs/encoders.md)。

## 从观测缓存建图

```bash
python -m semantic_mapping build --cache runs/demo/cache --out runs/three
python -m semantic_mapping verify --map runs/three --reference runs/demo/map
python -m semantic_mapping build --cache runs/demo/cache --policy legacy --out runs/legacy
python -m semantic_mapping view --map runs/three --out runs/three.html
python -m semantic_mapping export --map runs/three --out runs/three.ply
```

默认 `three` 复现三项评分。`--policy legacy` 在同样输入上用旧双项规则独立建图。两套 ID 编号只在各自地图内有效。新缓存要求 `manifest.json`。读取可信历史无清单缓存才加 `--legacy-cache`，这个选项和评分方案互相独立。

从缓存格式 2 起，`prepare` 和 `demo` 只把物体点云和文本向量写入每帧 NPZ。二维掩膜用于提取点云，取点后不再另存合并掩膜。保留原始分割文件和标注即可按需恢复轮廓。格式 1 的旧缓存可直接读取。

## 从相机和雷达建图

1. 为每帧准备转正的布尔掩膜。已有掩膜可直接使用。使用现成 NPZ 或逐实例黑白 PNG。具体格式见 [输入指南](docs/encoders.md)。
2. 用 `annotate` 生成编号图和空模板，`--stamp-ns` 取同一帧的实际曝光时间。保留模板中的来源信息，填好每个保留编号的标注。处理多帧时把完成的 `kfNNN.json` 集中放到 `annotations` 目录。
3. `prepare` 接受 LAB 格式的连续关键帧、状态、标定和单个曝光雷达数据库。可给逐帧文本特征目录，或把 `--vectors data/vectors` 换成 `--model models/bge-small-zh-v1.5` 在本机编码。之后按上节建图。

```bash
python -m semantic_mapping annotate --image data/raw/kf000.png \
  --masks data/masks/kf000-masks.npz --kf 0 --stamp-ns "$EXPOSURE_NS" --out runs/sheet000

python -m semantic_mapping prepare --frames data/frames.csv --map-id 0 \
  --keyframes data/keyframes.csv --states data/states.csv \
  --calibration data/calibration.json --bag data/full.db3 \
  --masks data/masks --annotations data/annotations \
  --vectors data/vectors --out runs/observations

python -m semantic_mapping build --cache runs/observations --out runs/map
```

`EXPOSURE_NS` 是十进制整数纳秒。以上数据路径代表本机自备文件。`prepare` 针对 720×540、旋转 180° 的 LAB 输入。其他传感器通过 [几何 API](docs/geometry.md) 接入。完整字段、分数和重建接口见 [数据与算法](docs/pipeline.md)。

## 回归与适用范围

```bash
python -m semantic_mapping verify-cache --cache runs/observations --reference data/reference-cache
python -m semantic_mapping verify --map runs/map --reference data/reference-map
```

两条命令都要求独立目录。前者比较输入摘要、筛选记录、向量、点序和数值。仅当两边都含旧版合并掩膜时才逐像素对比，`masks_compared` 记录实际对比的掩膜数。后者检查地图事件、全候选轨迹、计数、配置及每个体素数组，忽略历史耗时字段。跨 BLAS、CPU 和 OpenCV 版本可能出现浮点差异。

整理时在参考软件环境核对了 271 帧、890 条观测。复用既有分割结果、语义标注和向量，从 [Hilti SLAM Challenge 2021](https://hilti-challenge.com/dataset-2021) 的 LAB_Survey_2 曝光雷达重建的 629,319 个观测点逐项匹配。两种策略都复现了各自存档。三项评分生成 83 个 ID 和 55,059 个体素。历史人工检查仍有不同物体混用 ID、同一物体拆分的问题。该结果只用于软件回归，无法证明每个 ID 对应一个真实物体。

## 许可与数据

本版自研源码按[非商业研究许可](LICENSE)提供。先前副本已授予的许可继续有效。第三方软件、模型和数据有各自条款，详见 [第三方清单](THIRD_PARTY.md)。仓库包含分割调用代码，不含第三方预测器实现、模型权重、实景数据或站点标定。真实序列生成的 HTML 和 PLY 包含场景几何，请单独管理。
