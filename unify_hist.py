"""360 帧光影统一（直方图匹配去闪烁）

以 36 帧主体像素的合并亮度直方图作为统一参考，对每帧做单调 LUT 映射
（保持结构不变），并按斜率钳制（0.86–1.16）避免过度拉伸；
映射只作用在椅子本体（亮度按比例缩放，色相不变），背景随后重建为
纯白 255 + 深度固定的落地阴影与归一化接触阴影。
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
SLOPE_MIN, SLOPE_MAX = 0.86, 1.16


def obj_mask(lum):
    return lum.point(lambda v: 255 if v < THR_OBJ else 0).filter(ImageFilter.MaxFilter(3))


def base_bbox(obj, h):
    top, w = int(h * 0.82), obj.size[0]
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


def cdf_from(vals, bins=256):
    hist, _ = np.histogram(vals, bins=bins, range=(0, 256))
    c = np.cumsum(hist).astype(np.float64)
    return c / max(c[-1], 1)


def lut_for(vals, ref_cdf):
    """按参考分布做单调映射，并钳制每级斜率"""
    cur = cdf_from(vals)
    inv_ref = np.interp(np.linspace(0, 1, 256), ref_cdf, np.arange(256) + 0.5)
    raw = np.interp(cur, np.linspace(0, 1, 256), inv_ref)   # 256 级目标值
    slope = np.gradient(raw)
    slope = np.clip(slope, SLOPE_MIN, SLOPE_MAX)
    out = np.empty(256, dtype=np.float64)
    out[0] = raw[0]
    for i in range(1, 256):
        out[i] = out[i - 1] + slope[i]
    # 锚定到 128 中灰位置，避免整体漂移
    out += 128.0 - np.interp(128, np.arange(256), out)
    return np.clip(out, 0, 255)


def main():
    os.makedirs(DST, exist_ok=True)
    files = sorted(x for x in os.listdir(SRC) if x.lower().endswith(".jpg"))

    data, pooled = {}, []
    for f in files:
        im = Image.open(os.path.join(SRC, f)).convert("RGB")
        arr = np.asarray(im, dtype=np.float32)
        obj = obj_mask(im.convert("L"))
        m = np.asarray(obj) > 0
        lum = arr.mean(axis=2)
        data[f] = (arr, obj, lum, m)
        pooled.append(lum[m])
    ref_cdf = cdf_from(np.concatenate(pooled))

    before, after = [], []
    for f in files:
        arr, obj, lum, m = data[f]
        before.append(float(lum[m].mean()))
        lut = lut_for(lum[m], ref_cdf)
        new_lum = lut[np.clip(lum, 0, 255).astype(np.uint8)]
        gain = np.where(lum > 1, new_lum / np.maximum(lum, 1e-3), 1.0)
        gain = np.clip(gain, 0.75, 1.35)
        out_arr = np.where(m[..., None], np.clip(arr * gain[..., None], 0, 255), arr)
        after.append(float(out_arr.mean(axis=2)[m].mean()))

        # 背景重建
        w, h = arr.shape[1], arr.shape[0]
        pool = pool_depth(base_bbox(obj, h), w, h)
        raw = 255.0 - lum
        band = np.zeros_like(raw)
        band[int(base_bbox(obj, h)[1] - h * 0.03):, :] = 1.0
        contact = np.where((lum >= THR_BODY) & (band > 0),
                           np.clip(raw * CONTACT_GAIN, 0, CONTACT_CAP), 0.0)
        depth = np.maximum(pool, contact)
        depth = np.where(depth < 3, 0, depth)
        bg = np.clip(255 - depth, 0, 255)
        bg_img = Image.fromarray(bg.astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(1.2))
        bg_rgb = Image.merge("RGB", (bg_img, bg_img, bg_img))
        fg = Image.fromarray(out_arr.astype(np.uint8), "RGB")
        edge = obj.filter(ImageFilter.GaussianBlur(FEATHER))
        res = Image.composite(fg, bg_rgb, edge)
        res.filter(ImageFilter.UnsharpMask(radius=1.0, percent=20, threshold=3)).save(
            os.path.join(DST, f), quality=96, subsampling=0)
        print("ok", f, round(before[-1], 1), "->", round(after[-1], 1))

    print("主体亮度均值 前极差", round(max(before) - min(before), 1),
          "后极差", round(max(after) - min(after), 1))


if __name__ == "__main__":
    main()