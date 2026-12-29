# 准备分割结果与中文描述

建图的输入是实例掩膜、逐实例中文标注和文本向量。有现成观测缓存时可直接运行 `build`。没有缓存时，先为每张曝光图准备以下文件。可使用[自动流程](automatic.md)，也可从其他工具或人工标注导入。

## 1. 实例掩膜

LAB 读入的是相对原图旋转 180° 的布尔数组 `masks[N,540,720]`。同一像素可以属于多个掩膜。实例编号从 1 开始，`masks[0]` 对应编号 1。以下两种方式任选其一。

**已有 NPZ。** 文件按帧命名，每个文件存一帧的全部实例。用 Python 保存时可按以下格式写入。

```python
import numpy as np

def save_bank(path, masks):
    bank = np.asarray(masks)
    if bank.ndim != 3 or bank.dtype != np.bool_ or bank.shape[1:] != (540, 720):
        raise ValueError("expected bool[N,540,720]")
    with open(path, "xb") as stream:
        np.savez_compressed(stream, masks=bank)
```

**已有单实例 PNG。** 把一帧的所有掩膜放在同一目录，按 1、2、3 连续编号，例如 `001.png`。每张必须是尺寸一致的 8 位单通道二值图。0 表示背景，1 或 255 表示前景。原始方向用 `raw`，已经转正用 `upright`。导入会按数字顺序叠放，保留重叠区域。没有实例时请使用上面的 NPZ 方式，形状为 `(0,540,720)`。

```bash
mkdir -p data/masks data/vectors
python -m semantic_mapping.encoders masks data/instance-png/kf000 \
  data/masks/kf000-masks.npz --orientation raw
```

`sam_sha256` 是原缓存沿用的字段名，表示完整掩膜文件的 SHA-256。不同软件生成的掩膜均可接入。重新压缩或改变编号会改变来源绑定，必须同步更新标注和特征。不要沿用另一组图像的编号。

## 2. 编号与人工标注

从 `frames.csv` 获取同一帧的整型纳秒曝光时间，然后生成标注材料。原始图像传入未旋转版本。

```python
import csv
from semantic_mapping.annotate import write_sheet

with open("data/frames.csv", encoding="utf-8-sig") as stream:
    row = next(r for r in csv.DictReader(stream) if int(r["kf_id"]) == 0)
write_sheet("data/raw/kf000.png", "data/masks/kf000-masks.npz", 0, "runs/sheet000",
            stamp_ns=int(row["image_stamp_ns"]), map_id=0)
```

对照生成的 `upright.png`、`numbered.png` 和 `prompt.txt` 填写 `kf000.json`，保留顶层来源字段以及保留实例的全部原编号。去重后允许跳号。请把完成的 JSON 放到 `data/annotations`。`description` 描述物体自身，`context` 可以另记周边关系。标注没有自动联网步骤。

## 3. 文本向量

每个可建图根对象有两个向量，顺序为名称、自身描述。手动提供时，`data/vectors/kf000.npz` 使用形如 `kf000_02_vectors` 的键，对应两个单位向量组成的 `float32[2,D]` 数组。历史参考 D 为 512。所有帧必须使用同一特征空间。另用 `semantic_mapping.cache.text_digest(roots)` 计算整帧 `text_sha256`，`roots` 按原始编号升序排列。

若使用本地模型，可跳过独立提取步骤，直接把 `prepare` 的 `--vectors data/vectors` 换成 `--model models/bge-small-zh-v1.5`。先安装 `python -m pip install '.[text]'`，另行提供可信的模型目录，含配置、分词器和 `model.safetensors`。加载时只读取本地文件，禁用模型提供的远程自定义代码。参考 [BGE-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5/tree/7999e1d3359715c523056ef9478215996d62a620) 的模型文件 SHA-256 为 `354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026`，供核对。

需要分开处理时，可先输出根对象列表，再运行单帧命令。

```python
import json
from pathlib import Path
import numpy as np
from semantic_mapping.masks import prepare_masks

with np.load("data/masks/kf000-masks.npz", allow_pickle=False) as data:
    masks = data["masks"]
response = json.loads(Path("data/annotations/kf000.json").read_text(encoding="utf-8"))
merged, roots, audit = prepare_masks(0, masks, response)
with open("runs/roots.json", "x", encoding="utf-8") as file:
    json.dump(roots, file, ensure_ascii=False)
```

```bash
python -m semantic_mapping.encoders text runs/roots.json models/bge-small-zh-v1.5 \
  data/vectors/kf000.npz --kf 0
```

工具将名称和描述分别成批编码，取首个 token 的隐藏向量并做 L2 归一化。空帧只写摘要。请勿在向量目录里混放其他 JSON，同名 JSON 会被解释为历史特征来源记录。回到 [几何步骤](geometry.md) 或 [准备整段缓存](../README.md)。
