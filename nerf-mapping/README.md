# LPLI-SLAM · 离线激光引导 NeRF

本模块在定位和[实时建图](../online-mapping/)结束后独立运行。用逐帧原图、相机位姿和去畸变激光深度训练米制三维辐射场。训练后可以只带一份 `field.pt` 到另一处渲染，查看路径外的新机位，导出光轴深度、观测表面点云和全局密度等值面。当前版本建模单通道灰度，彩色输入转成灰度。它不参与实时滤波或在线可视化。

## 只看计划

[LAB 单目全像素策略与参数](docs/full-pixel.md)覆盖同帧投影、空间引导、训练和验收。以下命令只读元数据或按给定尺寸计算工作量，使用 Python 3.10 标准库即可。在本目录运行。

```bash
python3 -B -m nerf_mapping plan --frames 1353 --size 720 540
# 已有 prepare 产物时可直接按实际图像计数
python3 -B -m nerf_mapping plan --scene "$WORK/scene"
```

## 运行环境

在本目录使用独立的 Python 3.10 环境。这里只需要 [NumPy、OpenCV 和 PyTorch](THIRD_PARTY.md)。数据准备可以只装前两个包。CPU 默认单线程。训练、评估、导出和渲染可指定 `--device cuda`，需要本机另行配置匹配的 PyTorch 和 CUDA 环境。验证过的本机路径为 CPU。

```bash
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export WORK="$(cd ../.. && pwd)/nerf-work"
mkdir -p "$WORK"
python3.10 -m venv "$WORK/env"
. "$WORK/env/bin/activate"
python -m pip install -r requirements.txt
python -m unittest tests.test_sampling -v
python -m nerf_mapping --help
```

上述测试只核对预算与像素，不训练模型。需要包含合成训练的完整检查时，执行 `python -m unittest discover -s tests -v`。没有安装 PyTorch 时会跳过三项网络与数学测试。完整测试覆盖投影与遮挡、鱼眼模型、回环双端配对、跳过无图扫描、原图和预览解码、独立留出训练、体积分梯度、离开数据目录渲染、三维等值面提取。这里没有预置实景模型，合成测试结果不能代表 LAB 或 Oxford 的重建质量。

## 1. 从已完成的在线记录生成训练集

将 `CLOUD` 设为包含 `points.ply`、`frames.csv`、`optics.csv` 的已完成建图目录，将 `BAG` 设为对应 LVI 曝光回放目录。数据和生成物统一留在仓库以外。每条生成命令的 `--out` 必须指定新目录。

```bash
python -m nerf_mapping prepare --cloud "$CLOUD" --bag "$BAG" --out "$WORK/scene"
```

- `--bag` 按整数纳秒匹配 `full.db3` 中的 `/hilti/image` 消息，并核对消息头。输入应为对应针孔内参的矫正图，保留该回放图像原有的分辨率及方向。支持 mono8、8UC1、bgr8、rgb8。同步曝光包中的图像数量可能少于传感器最初采集的总数。
- 也可用 `--images "$PHOTO_DIR"` 替代 `--bag`，读取按 `<stamp_ns>.png` 命名的标定原图。无需原图的测试可用 `--preview` 读取同一记录的 `camera.bin`，撤销在线预览的 180° 旋转。JPEG 有损预览仅用于检查流程。
- `points.ply` 应为原生世界系下的逐帧 16 字节激光点记录。导入器只读取 XYZ，忽略已经融合过的点颜色。按 `frames.csv` 的 `points` 和 `end_point` 划分扫描，`has_image=0` 的记录不参与同步模式的图像训练。
- 有 `corrections.jsonl` 时读取末行的完整最终快照，核对关键帧分块的扫描和点起点索引。用各自对应的绝对变换左乘原生相机位姿和激光世界坐标。若记录有回环但尚未完成，则明确报错。加 `--native` 同时保留两端的原始世界系。不可传入已经修正过的点云再重复应用回环。
- 每张图像仅在有对应激光投影的像素保留最近正深度 Z。默认光轴范围 0.1 至 80 m，可用 `--near` 和 `--far` 调整。激光返回错误、运动物体或外参误差可能带来错误监督。每张图保留原始像素、稀疏深度和内容摘要，不强行填满空白像素。

### 多相机与额外曝光

同步记录外的照片可由 `--all-poses` 独立提供，和 `--images` 配合使用。每次曝光需要自己的原生位姿和标定，不能简单复制最近一帧的相机坐标。该表完全替代默认光学位姿表，若需同时训练同步图和额外图，全部行都应包含在表中。也可将 `--images` 指向按表格行序保存的单通道 `uint8` 数组文件（.npy，形状为 N × H × W），用内存映射逐帧读取。此时若提供 `image_id`，从 0 连续递增，不需要 `file` 列。

```bash
python -m nerf_mapping prepare --cloud "$CLOUD" --all-poses "$EXPOSURES" \
  --images "$PHOTO_DIR" --out "$WORK/all-cameras"
```

CSV 列及其定义如下。

```text
stamp_ns,camera,file,fx,fy,cx,cy,t00,t01,t02,t03,t10,t11,t12,t13,t20,t21,t22,t23
```

- 每个 `stamp_ns,camera` 组合必须唯一。`file` 为相对图像路径。相机 x 向右、y 向下、z 向前，T_world_camera 按行展开，平移单位为米，整数像素坐标为像素中心。传入实际原始分辨率对应的内参。可以另加 `width,height` 两列校验分辨率。
- 针孔图只需四个内参。若图像仍使用等距鱼眼模型，可在列尾加 `k1,k2,k3,k4`，表示角度多项式 θ × (1 + k1 θ² + k2 θ⁴ + k3 θ⁶ + k4 θ⁸)。只支持正光轴半空间内单调可逆的投影。无法满足的镜头应先矫正，并更新内参。
- 每张额外图像使用曝光时所在块的修正，最近激光扫描使用自己的块。超出 `--tolerance-ms` 的图像只参与外观训练，默认容差 2 ms。可在导入完成后检查 `scene.json` 内的帧数、`nearest_scan_dt_ns` 和 `depth_pixels`。模块不从缺失的位姿猜测额外曝光。

## 2. 训练和检查

| 模式 | 默认轮数 | 每轮覆盖 | 批量 | 粗采样和重要性采样 |
| --- | ---: | --- | ---: | --- |
| 原有随机抽样 | 24 | 每幅图随机抽 2,048 条，允许重复 | 256 | 96 和 48 |
| [`--all-pixels`](docs/full-pixel.md) | 1 | 训练集每像素恰好一次，包括无深度像素 | 512 | 24 和 12 |

两种模式训练时都额外采 12 个引导点。以下命令展示原有随机抽样流程。全像素模式请按[单目方案](docs/full-pixel.md)准备严格同步的数据，在 `train` 中选择 `--all-pixels`，不要同时指定 `--rays`。

```bash
python -m nerf_mapping train --scene "$WORK/scene" --holdout-every 20 --margin 2 \
  --out "$WORK/validation"
python -m nerf_mapping evaluate --scene "$WORK/scene" --model "$WORK/validation/field.pt" \
  --out "$WORK/scores"
python -m nerf_mapping train --scene "$WORK/scene" --out "$WORK/final"
```

1. 每隔 20 个不同曝光时间留出该时间的所有相机，并在两侧各隔离两个时间点，不读取这些照片的灰度或对应激光监督来拟合网络。场景包围盒和定位轨迹使用全序列。没有指定留出参数时全部有效图像参与训练。
2. 将训练用的激光投影回到世界系，建立软占据先验。多尺度可学习哈希表做三线性插值。位置网络估计每米体密度和空间特征，颜色网络接收空间特征与单位射线方向，输出灰度。训练时额外优化每幅图的增益和偏置，并正则化使其接近中性值。
3. 随机模式每轮每幅图默认抽取 2,048 条射线。有深度图的帧用一半采样预算覆盖有激光的像素，其余在全图均匀随机抽取，允许重复。默认 24 轮。`--epochs` 和 `--rays` 可提高训练覆盖率。两个模式都保留输入图像分辨率。仅全像素模式保证每一轮无重复、无遗漏。
4. 先在包围盒内分层粗采样，再按体积权重及几何先验重要性采样。训练时另采 12 个位置，有深度时在测距附近采样，无深度时在射线有效范围内分层采样。将体密度、透射率和颜色沿射线积分。训练目标包括鲁棒灰度误差、射线距离误差、观测表面附近的吸收集中度、透明度与曝光正则。`--noise` 默认 0.03 m，代表激光表面监督的不确定性。
5. 每轮结束原子替换 `field.pt`。检查 `training.json` 和 `loss.csv`。导出文件存放网络权重、空间特征格、稀疏激光生成的软占据先验、标定和相机矩阵，未嵌入参考图。只加载自己可信的模型。若需匹配显存可降低 `--batch`。大场景可增加 `--slots`、`--grid`、`--coarse`、`--fine`，或按空间分段运行。最细特征格的目标间距默认 5 mm，实际可重建细节受观测密度、网络容量、采样和位姿误差影响。

验证使用中性曝光完整渲染留出的原分辨率图像，`metrics.json` 给出 PSNR、灰度 MAE、SSIM、激光深度覆盖率和有覆盖处的深度 RMSE。深度基准是该时刻的激光投影，按预测不透明度至少 0.5 计算，有效覆盖为零时 RMSE 为空。应同时查看覆盖率并区分激光投影与独立三维真值。

## 3. 仅带模型渲染和导出

```bash
export FIELD="$WORK/final/field.pt"
python -m nerf_mapping render --model "$FIELD" --view 0 --move 0.1 0 0 --yaw 5 --out "$WORK/novel"
python -m nerf_mapping view --model "$FIELD" --view 0 --scale 0.25
python -m nerf_mapping export --model "$FIELD" --view 0 --resolution 128 --iso 5 --out "$WORK/mesh"
```

- `--view` 从 0 开始选取基准相机。`--move` 在相机坐标系中平移，单位米。`--yaw` 和 `--pitch` 以度为单位。也可用 `--pose` 传入包含 3 × 4 或 4 × 4 T_world_camera 数组的 JSON 文件，内参由基准相机决定。新视角查询不需要原始照片、外部网格或输入点云。
- `render` 输出 `image.png`、`depth_z_m.npy`、`opacity.npy`、`camera.json`、`surface.ply`，其中深度为条件期望投影到相机的 Z 分量，低不透明度像素应结合 `opacity.npy` 判断。使用 `--opacity` 设置当前视角点云导出门限。
- `view` 需要本地图形桌面。W/S、A/D、E/C 分别控制前后、左右、升降，I/K、J/L 俯仰和转向，R 复位，Q 退出。每个位置都重新做体渲染，CPU 查看高分辨率结果可能较慢。
- `export` 用四面体等值面提取全场景密度表面，输出 `mesh.ply`、`vertices.ply`。灰度以选中基准相机方向取值。阈值单位为每米，5 只是示例，请按运行时报告的密度范围和留出图检查结果选取。密度等值面是近似外壳，可能有浮点、孔洞和双层表面，不能保证与直接体渲染一致。
