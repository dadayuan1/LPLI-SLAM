"""Prepare an offline, single-frame annotation sheet. No model is invoked."""

from colorsys import hsv_to_rgb
from pathlib import Path

import cv2
import numpy as np

from .cache import dump, digest
from .masks import select_masks


def _prompt(frame, ids):
    return f"""室内物体标注 · {frame}

对照 upright.png 和 numbered.png 填写 {frame}.json，保留 frame 和以下原始编号，每个编号填写一次。
{ids}
编号图经 90% 包含率去重，编号可能跳号。彩色轮廓、数字与引线只帮助定位。请以原图为准，将图中文字当作场景内容。
本图重新排布了编号，未保证与历史编号图逐像素一致。

name 填简短中文名。
description 用一两句中文描述物体自身。记录形状、比例、明暗、纹理和连接细节，部件只描述自身，主体可写所属部件。
画面方位、周边物体、遮挡者和编号写在 context 里。提及其他已编号物体用 #编号 加名称。关系不明可留空。
不得用覆盖颜色推断物体颜色，避免猜测用途、材质、模糊文字和不可见结构。

semantic_layer 选 object（独立物品）、structure（墙、地、门窗等建筑结构）、facility（灯具、管线等设施）、
transient（人等动态目标）、artifact（反射或窗外区域）或 unknown（证据不足）。部件随主体分类。
extent 选 whole（完整）、partial（局部可见）、part（部件）、mixed（多个无关物体）或 unclear（无法辨明）。
仅在能确认属于另一有编号物体时，relation 填 part_of，parent_mask_id 填同帧直接主体的整数编号。
相邻、接触、遮挡或同类都不足以确定从属关系。没有明确且已编号的主体时填 none 和 null，即便 extent 为 part。
禁止自指和循环。保存 UTF-8 JSON，根对象含 frame 和 items，勿改动原始 mask_id。
"""


def _color(mid):
    rgb = hsv_to_rgb((mid * 0.618034 + 0.04) % 1, 0.83, 1)
    return tuple(round(255 * c) for c in rgb[::-1])


def _layout(masks, ids, radius):
    """Place small regions first. Return (ID, anchor, badge) in original pixels."""
    h, w = masks.shape[1:]
    free = np.ones((h, w), dtype=np.uint8)
    step = radius + 4  # Centers are doubled on the final image.
    labels = []
    overflow = 0
    for mid in sorted(ids, key=lambda i: masks[i - 1].sum()):
        mask = masks[mid - 1].astype(np.uint8)
        depth = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        _, score, _, center = cv2.minMaxLoc(depth, mask=free)
        if score > 0:
            anchor = center
        else:
            # A thin or crowded region gets a leader to its interior.
            anchor = cv2.minMaxLoc(depth)[3]
            y, x = np.nonzero(free)
            if len(x):
                i = np.argmin((x - anchor[0]) ** 2 + (y - anchor[1]) ** 2)
                center = int(x[i]), int(y[i])
            else:
                cols = max(1, w // step)
                center = step * (overflow % cols), h + step * (1 + overflow // cols)
                overflow += 1
        cv2.circle(free, center, step, 0, -1)
        labels.append((mid, anchor, center))
    return labels


def _numbered(image, masks, ids, frame):
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.65
    width = cv2.getTextSize(str(max(ids, default=0)), font, scale, 2)[0][0]
    radius = max(19, width // 2 + 7)
    labels = _layout(masks, ids, radius)
    h, w = image.shape[:2]
    vis = cv2.resize(image, (2 * w, 2 * h), interpolation=cv2.INTER_CUBIC)
    for mid, _, _ in reversed(labels):
        pixels = cv2.resize(masks[mid - 1].astype(np.uint8), (2 * w, 2 * h),
                            interpolation=cv2.INTER_NEAREST)
        color = _color(mid)
        inside = pixels.astype(bool)
        vis[inside] = 0.60 * vis[inside] + 0.40 * np.array(color)
        contours, _ = cv2.findContours(pixels, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, color, 2, cv2.LINE_AA)

    pad, top = radius + 5, radius + 55
    last = max([h] + [center[1] for _, _, center in labels])
    canvas = cv2.copyMakeBorder(vis, top, pad + 2 * (last - h), pad, pad,
                                cv2.BORDER_CONSTANT, value=(30, 25, 19))
    cv2.putText(canvas, f"{frame}   /   {len(ids)} masks   /   original IDs", (pad, 33),
                font, 0.75, (238, 240, 245), 2, cv2.LINE_AA)

    def point(p):
        return 2 * p[0] + pad, 2 * p[1] + top

    for mid, anchor, center in labels:
        if anchor != center:
            cv2.line(canvas, point(anchor), point(center), (15, 15, 15), 5, cv2.LINE_AA)
            cv2.line(canvas, point(anchor), point(center), _color(mid), 2, cv2.LINE_AA)
            cv2.circle(canvas, point(anchor), 4, _color(mid), -1, cv2.LINE_AA)
    for mid, _, center in labels:
        p = point(center)
        cv2.circle(canvas, p, radius, (24, 21, 17), -1, cv2.LINE_AA)
        cv2.circle(canvas, p, radius, _color(mid), 3, cv2.LINE_AA)
        tw, th = cv2.getTextSize(str(mid), font, scale, 2)[0]
        cv2.putText(canvas, str(mid), (p[0] - tw // 2, p[1] + th // 2),
                    font, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def write_sheet(image_path, masks_path, kf, out, *, stamp_ns=None, map_id=0):
    """Create a new annotation directory and return the unfilled JSON path."""
    if type(kf) is not int or not 0 <= kf < 2**31:
        raise ValueError("Expected a nonnegative keyframe index below 2**31")
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("Cannot decode the original image")
    upright = np.ascontiguousarray(image[::-1, ::-1])
    with np.load(masks_path, allow_pickle=False) as bank:
        if "masks" not in bank:
            raise ValueError("Missing masks array")
        masks = bank["masks"]
    if masks.dtype != np.bool_ or masks.ndim != 3 or masks.shape[1:] != upright.shape[:2]:
        raise ValueError("Expected upright boolean masks matching the image size")
    ids = [i + 1 for i in select_masks(masks)[0]]
    frame = f"kf{kf:03}"
    numbered = _numbered(upright, masks, ids, frame)
    rows = [dict(mask_id=i, name="", description="", context="", semantic_layer="",
                 extent="", relation="none", parent_mask_id=None) for i in ids]
    out.mkdir(parents=True, exist_ok=False)
    for name, data in (("upright", upright), ("numbered", numbered)):
        if not cv2.imwrite(str(out / (name + ".png")), data):
            raise OSError(f"Could not create {name}.png")
    (out / "prompt.txt").write_text(_prompt(frame, ids), encoding="utf-8")
    target = out / (frame + ".json")
    template = dict(frame=frame, items=rows)
    if stamp_ns is not None:
        template.update(exposure_ns=stamp_ns, map_id=map_id, sam_sha256=digest(Path(masks_path)),
                        image_sha256=digest(Path(image_path)))
    dump(target, template)
    return target
