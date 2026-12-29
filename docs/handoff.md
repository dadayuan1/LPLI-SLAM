# 从 LVI 的 LAB 回放生成物体地图

下列 Bash 命令从仓库根目录执行。先完成[定位回放](../lvi/README.md)和[语义环境安装](../README.md)。沿用 `LVI_WORK`、`LVI_VENV`、`RUN`、`BAG` 和 `SEMANTIC_PYTHON`。`RUN` 是已完成的回放目录，`BAG` 是该次回放使用的曝光包目录。不要把运行结果放到源码树中。

## 1. 验收和导出

```bash
umask 077
unset PYTHONPATH
export MAP_ID=0
export HANDOFF="$LVI_WORK/scene-map-$MAP_ID"
"$LVI_VENV/bin/python3" -B lvi/scripts/verify_run.py "$RUN" &&
  "$SEMANTIC_PYTHON" -B tools/export_semantic_inputs.py \
    --run "$RUN" --bag "$BAG/full.db3" --map-id "$MAP_ID" --out "$HANDOFF"
```

每次选一张地图和一个新目录。LAB 的 cam0 传感器输出 1440 × 1080 鱼眼图。先按[定位输入契约](../lvi/docs/architecture.md)预处理厂商包，得到用于回放的 720 × 540 去畸变针孔图。交接工具仅处理已关闭的单文件 SQLite 曝光包，要求小端 CDR、`/hilti/image` 的单通道 8 位针孔图和 `/livox/exposure_lidar` 的 Livox CustomMsg。

- [原生位姿导出](../lvi/scripts/export_trajectory.py)把每个已提交关键帧与 ±2,000 ns 内唯一的滤波状态对应，核对内参，并计算 `T_WC = T_WB × T_BC`。`cameras.csv` 同时记录前端时间 `kf_stamp_ns` 和曝光状态时间 `stamp_ns`。长度使用米，四元数按 `qx,qy,qz,qw` 排列。
- [导出工具](../tools/export_semantic_inputs.py)按 `map_id` 筛选连续关键帧。曝光时间使用整数纳秒，必须各有一条同时间的图像与雷达记录，且两条消息的头时间都与数据库时间相等。雷达内容由后续 `prepare` 解码。任意错位、缺失或重复都会中止。请使用同一次回放的包，时间一致本身无法鉴别传感器内容。
- `frames.csv` 记录相机中心和 `raw/` 下的文件名。由于交接双方已统一使用曝光时间，`pose_stamp_offset_ns` 为零。`source.json` 记录 `keyframes.csv`、`states.csv`、`calibration.json`、曝光数据库、两份导出表和每张导出图的 SHA-256。输出目录仅当前用户可访问。
- 即使两次回放使用同一个曝光包，提交的关键帧集合也可能不同。重用掩膜或标注前先核对地图、曝光时间、图像像素和掩膜摘要。相同的 `kf000` 文件名不表示同一次曝光。

## 2. 自动标注或手动准备

完成第 1 步后，可直接使用[自动流程](../semantic-mapping/docs/automatic.md)完成剩余步骤。先设置独立的 `SAM_PYTHON`、本地 `SAM` 和 `BGE` 权重位置。以下命令会通过 Codex CLI 向模型服务发送转正图和编号图。只需本地分割时移除 `--send-images` 并加 `--stage segment`。

```bash
(
  cd semantic-mapping || exit 1
  "$SEMANTIC_PYTHON" -B -m semantic_mapping auto \
    --handoff "$HANDOFF" --sam-weights "$SAM" --sam-python "$SAM_PYTHON" \
    --run "$RUN" --bag "$BAG/full.db3" --model "$BGE" --send-images \
    --out "$LVI_WORK/objects-auto"
)
```

自动流程完成后，地图在 `objects-auto/result/`。以下内容供已有掩膜或手工标注流程使用。

### 手动准备掩膜、标注和文本向量

`raw/` 中的针孔图保持曝光包中的朝向。实例分割由外部工具或人工完成。示例从第一行读出帧号与时间，假设对应实例二值图已在 `$HANDOFF/instance-png/kfNNN/` 下按 `001.png`、`002.png` 连续编号。

```bash
mkdir -p "$HANDOFF"/{masks,annotations,vectors}
read -r KF NS < <("$SEMANTIC_PYTHON" - "$HANDOFF/frames.csv" <<'PY'
import csv, sys
with open(sys.argv[1], newline="") as f:
    first = next(csv.DictReader(f))
    print(first["kf_id"], first["image_stamp_ns"])
PY
)
printf -v TAG 'kf%03d' "$KF"
(
  cd semantic-mapping || exit 1
  "$SEMANTIC_PYTHON" -m semantic_mapping.encoders masks \
    "$HANDOFF/instance-png/$TAG" "$HANDOFF/masks/$TAG-masks.npz" --orientation raw &&
  "$SEMANTIC_PYTHON" -m semantic_mapping annotate --image "$HANDOFF/raw/$TAG.png" \
    --masks "$HANDOFF/masks/$TAG-masks.npz" --kf "$KF" --stamp-ns "$NS" \
    --map-id "$MAP_ID" --out "$HANDOFF/sheet-$TAG"
)
```

`--orientation raw` 将原方向掩膜旋转 180°。若已经转正，传 `upright`。已有符合要求的布尔 NPZ 可跳过 PNG 导入。按[输入指南](../semantic-mapping/docs/encoders.md)对每一帧完成标注，保留模板的来源字段，将 `kfNNN.json` 和 `kfNNN.npz` 分别放入 `annotations/` 和 `vectors/`。向量也可以通过用户自备的本地文本模型生成。

## 3. 复核来源、生成和查看地图

保持原 `RUN`、`BAG` 以及导出目录内容不变。下面先用 `--verify` 核对文件摘要。存在 `annotations/` 时，还要求每份模板的 `frame`、`map_id`、`exposure_ns`、`image_sha256` 和 `sam_sha256` 对应本帧及当前掩膜文件。任一项变化都会在建图前停止。该检查用于识别意外混用文件。直接运行独立包的 `prepare` 不会自动读取这份交接清单。

```bash
(
  set -e
  "$SEMANTIC_PYTHON" -B tools/export_semantic_inputs.py --verify "$HANDOFF" \
    --run "$RUN" --bag "$BAG/full.db3" --map-id "$MAP_ID"
  cd semantic-mapping
  "$SEMANTIC_PYTHON" -m semantic_mapping prepare \
    --frames "$HANDOFF/frames.csv" --keyframes "$HANDOFF/cameras.csv" --map-id "$MAP_ID" \
    --states "$RUN/data/states.csv" --calibration "$RUN/data/calibration.json" \
    --bag "$BAG/full.db3" --masks "$HANDOFF/masks" --annotations "$HANDOFF/annotations" \
    --vectors "$HANDOFF/vectors" --out "$HANDOFF/cache"
  "$SEMANTIC_PYTHON" -m semantic_mapping build --cache "$HANDOFF/cache" --out "$HANDOFF/map"
  "$SEMANTIC_PYTHON" -m semantic_mapping view --map "$HANDOFF/map" --out "$HANDOFF/index.html"
  "$SEMANTIC_PYTHON" -m semantic_mapping export --map "$HANDOFF/map" --out "$HANDOFF/objects.ply"
)
```

`--keyframes` 使用本次导出的 `cameras.csv`。`prepare` 用原生机体状态对雷达点做运动补偿，`build` 默认用三项评分。即使运行时开启了局部 BA 或回环，这里仍使用原生滤波轨迹。若使用优化轨迹，需先同步变换所有扫描、关键帧和相机中心并重新投影。PLY 是物体体素点云。数据格式见[建图算法与输出](../semantic-mapping/docs/pipeline.md)。

[合成测试](../tests/test_handoff.py)使用已知外参、两帧掩膜和文本向量贯通全部交接步骤，不需要实景数据。执行 `"$SEMANTIC_PYTHON" -B -m unittest discover -s tests -v` 可单独验证。
