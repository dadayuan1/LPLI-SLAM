# LAB 关键帧自动分割与标注

`auto` 接受已完成的 LVI 关键帧导出目录。单独选择一条 LAB 序列，依次运行本地 SAM、视觉语言模型、BGE 和三维建图。每次只处理一个关键帧。SAM 进程退出后再启动语言模型调用，全部标注就绪后才加载文本编码器。原来的手工标注、外部掩膜和直接读缓存的入口仍可单独使用。

## 环境与数据

- 在语义包目录内用 Python 3.10 环境安装 `python -m pip install '.[text]'`。将 `SEMANTIC_PYTHON` 指向该环境的 Python，将 `BGE` 指向包含分词器和 `model.safetensors` 的本地 BGE-small-zh-v1.5 目录。参考权重见[输入指南](encoders.md)。
- 自动分割使用 Meta 官方 SAM 2.1 Hiera Large，安装步骤见下方。若使用已有布尔掩膜，可跳过 SAM 安装，将两项 SAM 参数一起换成 `--masks "$MASK_DIR"`。只使用个人有权使用的掩膜和标注。
- 指定 `--send-images` 后，标注阶段通过已登录的本机 Codex CLI 请求视觉模型。只在允许上传对应场景时开启。每次请求提供当前帧转正原图、带编号的叠加图、中文标注指令与输出结构。重试可能产生额外费用。请勿把凭据写入配置、命令行或仓库。既有标注配合手动 `prepare` 可全程离线。
- 历史命令使用 `gpt-6.3-astra`，这里保留为默认模型名。可用 `--vlm-model` 指定账户可用且支持双图、结构化输出的模型。需要支持 `exec`、`--ephemeral`、`--ignore-user-config`、`--output-schema`、`-i` 和 `-o` 的 Codex CLI。本地对照版本为 0.177.1。模型不可用会停止，不自动更换模型。外部工具和模型的条款见[依赖说明](../THIRD_PARTY.md)。
- `HANDOFF` 是合仓工具 `tools/export_semantic_inputs.py` 导出的目录，含 `source.json`、`frames.csv`、`cameras.csv` 和 `raw/`。`RUN` 为对应的 LVI 回放目录，`BAG` 为包含 `full.db3` 的曝光包目录。地图编号取自导出清单，使用原生滤波位姿。
- LAB 的 cam0 传感器输出 1440 × 1080 鱼眼图。`raw/` 保存曝光包中已去畸变的 720 × 540 针孔图，保持回放朝向。SAM 分割前会自动旋转 180°，无需手动转正。

## 本地自动分割环境

在 Ubuntu 22.04 和 Python 3.10 下，先将 `LVI_WORK` 指向源码目录以外、可写的工作目录。以下步骤需联网，单独安装 [Meta 官方实现](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4)及[原版模型](https://huggingface.co/facebook/sam2.1-hiera-large/blob/main/sam2.1_hiera_large.pt)。需要 Git、curl、约 857 MiB 的权重空间以及 Python 环境空间。首次安装用新目录，保留可编辑安装所需的上游源码。

```bash
(
  set -eu
  cd "${LVI_WORK:?set LVI_WORK first}"
  python3.10 -m venv sam-env
  p="$PWD/sam-env/bin/python"
  "$p" -m pip install -U pip 'setuptools==81.0.0' wheel
  "$p" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.12.1 torchvision==0.27.1
  "$p" -m pip install numpy==2.2.6 opencv-python==4.13.0.92 hydra-core==1.3.2 iopath==0.1.10
  git clone --filter=blob:none --no-checkout https://github.com/facebookresearch/sam2.git meta-sam2
  git -C meta-sam2 sparse-checkout set --no-cone '/sam2/' '/LICENSE*' '/README.md' '/setup.py' '/pyproject.toml'
  git -C meta-sam2 checkout --detach 2b90b9f5ceec907a1c18123530e92e794ad901a4
  SAM2_BUILD_CUDA=0 "$p" -m pip install --no-build-isolation -e ./meta-sam2
  "$p" -m pip check
  test ! -e sam2.1_hiera_large.pt
  curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt -o sam2.1_hiera_large.pt.part
  echo '2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318  sam2.1_hiera_large.pt.part' | sha256sum -c -
  mv -n sam2.1_hiera_large.pt.part sam2.1_hiera_large.pt
)
export SAM_PYTHON="$LVI_WORK/sam-env/bin/python"
export SAM="$LVI_WORK/sam2.1_hiera_large.pt"
```

运行时仅使用 CPU。工作进程校验本地权重、构建入口、掩膜生成器、图像预测器和配置文件，不自动下载或安装。发行包不含上游实现与权重。许可和具体核验范围见[第三方清单](../THIRD_PARTY.md)。

**旧结果迁移**。此前使用的 `sam2.1_l.pt` 来自另一套实现，改名无法通过检查。复用旧分割时直接指定 `--masks`，已有语义结果可继续使用原来的缓存。重新分割请使用全新输出目录。官方预处理和候选筛选与历史实验有差异，掩膜数量、边界和编号可能变化，不能直接套用旧编号标注。

## 一次运行

在语义包目录下执行。输出必须位于源码树外，首次运行使用全新目录。以下命令显式开启外部图像标注。试跑时可加 `--limit 2` 只处理前两帧。

```bash
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$SEMANTIC_PYTHON" -B -m semantic_mapping auto \
  --handoff "$HANDOFF" --out "$LVI_WORK/objects-auto" \
  --sam-python "$SAM_PYTHON" --sam-weights "$SAM" \
  --send-images --run "$RUN" --bag "$BAG/full.db3" --model "$BGE"
```

## 分段执行与恢复

```bash
common=(--handoff "$HANDOFF" --out "$LVI_WORK/objects-short"
        --sam-python "$SAM_PYTHON" --sam-weights "$SAM" --limit 2)

# 先只在本机分割，不发起任何标注请求。
"$SEMANTIC_PYTHON" -B -m semantic_mapping auto "${common[@]}" --stage segment

# 明确允许发送两张图像后，按帧调用模型，保留通过校验的结果。
"$SEMANTIC_PYTHON" -B -m semantic_mapping auto "${common[@]}" \
  --resume --stage annotate --send-images

# 所有标注齐备后，不带发送选项，独立生成三维物体地图。
"$SEMANTIC_PYTHON" -B -m semantic_mapping auto "${common[@]}" \
  --resume --run "$RUN" --bag "$BAG/full.db3" --model "$BGE"
```

- 可选 `--start-kf 98 --limit 2` 表示只处理 KF098 和 KF099，该子序列从空地图起步，保留原始关键帧编号。默认处理全部关键帧。
- 出错后用相同的导出、范围、分割来源和模型参数加 `--resume` 重试。每次只跳过摘要核对通过的中间结果。恢复时仍需显式传入 `--send-images` 才能补发缺失标注。已完成的地图不会被覆盖。变更输入、切换模型或扩大试跑范围请使用新目录。
- `--threads` 默认 2。`--timeout` 默认 600 秒，按单张图像分割或单次模型调用计。`--retries` 默认 0，最多 3 次额外标注尝试。超时、非法回复或校验失败均会报告错误。未写入进度的请求可能需要重发。
- 本机 SAM 生成 `masks/kfNNN-masks.npz`。已有掩膜从原位置读取。若同目录有历史帧表或上层有自动流程进度表，会核对曝光时间或导出摘要。对于只有 NPZ 的输入，使用者须核实图像和方向，文件名相同不能证明是同一次曝光。保留单份输入用于断点续跑，合并后的二维掩膜不再写入观测缓存。
- `annotations/kfNNN.json` 保存对象自身描述、上下文、语义层、可见范围和从属关系，绑定地图、曝光时间、图像及掩膜摘要。编号图和转正图仅临时生成。进度记录在 `progress.json`。不要公开这些含场景信息的文件。
- `result/` 在建图和导出都成功后才出现。打开 `index.html` 查看地图，`objects.ply` 供点云软件读取。目录还含 `cache/`、`map/` 和子序列使用的帧表。

## 与原实验的对应

将原图旋转 180° 并转换为 RGB，使用官方配置的 1024 像素推理边长、14 × 14 提示网格、每批 24 个点、0.72 预测 IoU 阈值和 0.88 稳定度阈值，输出 720 × 540 二值掩膜。按 90% 包含率去重，保留原编号。空帧跳过模型调用。当前编号图使用仓库已有的排版和引线，提示词保留原任务的分层、描述与部件规则，输出增加结构校验。新推理结果可能与历史标注不同。

模型只生成标注。程序校验编号、从属关系和分类，将部件合入主体，再按 [物体选取与关联规则](pipeline.md) 保留合格物体，调用本地 BGE 分别编码名称和自身描述。后续沿用三扫激光投影、三项评分和 4 cm 体素建图。
