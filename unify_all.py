"""360 帧统一背景与光影（消除旋转闪烁）

在 whiten16 的纯白底 + 统一落地阴影基础上，再加一步「主体光影归一」：
- 逐帧统计椅子本体的 RGB 均值；
- 以 36 帧的中位数作为统一目标，对整帧施加带钳制的通道增益（0.90–1.10），
  抹平逐帧亮度/色温漂移，同时不破坏网布纹理与塑胶明暗关系；
- 之后重新合成背景：纯白 255 + 深度固定的投影与归一化接触阴影。
"""
import os
import numpy as np
from PIL import Image, ImageFilter

SRC = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd"
DST = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd_unified"

THR_OBJ = 205
THR_BODY = 120
FEATHER = 0.7
POOL_DEPTH = 46
CONTACT_GAIN = 1.5
CONTACT_CAP = 42
W_RATIO = 0.50
H_RATIO = 0.085
Y_OFFSET = 0.012
GAIN_MIN, GAIN_MAX = 0.90, 1.10


def obj_mask(lum):
    return lum.point(lambda v: 255 if v < THR_OBJ else 0).filter(ImageFilter.MaxFilter(3))


def body_stats(arr, mask):
    m = mask > 0
    if m.sum() < 100:
        return np.array([128.0, 128.0, 128.0])
    return np.array([arr[..., c][m].mean() for c in range(3)], dtype=np.float32)


def base_bbox(obj, h):
    top = int(h * 0.82)
    w = obj.size[0]
    px = obj.load()
    xs, ys = [], []
    for y in range(top, h):
        for x in range(w):
            if px[x, y]:
                xs.append(x)
                ys.append(y)
    if not xs:
        return (int(w * 0.3), h - 10, int(w * 0.7), h - 10)
    return (min(xs), min(ys), max(xs), max(ys))


def pool_depth(bbox, w, h):
    x0, _, x1, y1 = bbox
    cx = (x0 + x1) / 2.0
    bw = max(60.0, float(x1 - x0))
    rx, ry = bw * W_RATIO, bw * H_RATIO
    cy = y1 - h * Y_OFFSET
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    return (np.clip(1.0 - r, 0.0, 1.0) ** 1.7) * POOL_DEPTH


def render(arr, obj, bbox, h):
    w = arr.shape[1]
    lum = arr.mean(axis=2)
    pool = pool_depth(bbox, w, h)
    raw = 255.0 - lum
    band = np.zeros_like(raw)
    band[int(bbox[1] - h * 0.03):, :] = 1.0
    contact = np.where((lum >= THR_BODY) & (band > 0),
                       np.clip(raw * CONTACT_GAIN, 0, CONTACT_CAP), 0.0)
    depth = np.maximum(pool, contact)
    depth = np.where(depth < 3, 0, depth)
    bg = np.clip(255 - depth, 0, 255)
    bg_img = Image.fromarray(bg.astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(1.2))
    bg_rgb = Image.merge("RGB", (bg_img, bg_img, bg_img))
    fg = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    edge = obj.filter(ImageFilter.GaussianBlur(FEATHER))
    return Image.composite(fg, bg_rgb, edge)


def main():
    os.makedirs(DST, exist_ok=True)
    files = sorted(x for x in os.listdir(SRC) if x.lower().endswith(".jpg"))

    # 第一遍：统计主体均值
    stats, masks, arrs = [], {}, {}
    for f in files:
        im = Image.open(os.path.join(SRC, f)).convert("RGB")
        arr = np.asarray(im, dtype=np.float32)
        lum = im.convert("L")
        obj = obj_mask(lum)
        masks[f] = obj
        arrs[f] = arr
        stats.append(body_stats(arr, np.asarray(obj)))
    stats = np.array(stats)
    target = np.median(stats, axis=0)
    print("统一目标 RGB:", np.round(target, 1))
    print("归一前偏差:", np.round(stats.max(axis=0) - stats.min(axis=0), 1))

    after = []
    for f, st in zip(files, stats):
        gain = np.clip(target / np.maximum(st, 1e-3), GAIN_MIN, GAIN_MAX)
        arr = np.clip(arrs[f] * gain[None, None, :], 0, 255).astype(np.float32)
        im2 = Image.fromarray(arr.astype(np.uint8), "RGB")
        after.append(body_stats(arr, np.asarray(masks[f])))
        out = render(arr, masks[f], base_bbox(masks[f], arr.shape[0]), arr.shape[0])
        out = out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=22, threshold=3))
        out.save(os.path.join(DST, f), quality=96, subsampling=0)
        print("ok", f, np.round(gain, 3))

    after = np.array(after)
    print("归一后偏差:", np.round(after.max(axis=0) - after.min(axis=0), 2))


if __name__ == "__main__":
    main()