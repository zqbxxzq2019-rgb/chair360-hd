"""360 帧光影统一（黑场/白场对齐）

用每帧椅子本体的 p20 / p90 作为阴影端与高光端，把 36 帧对齐到同一组
参考端点（取中位数），即统一曝光与对比；增益钳制 0.85–1.18，色相按比例保留。
随后重建背景：纯白 255 + 深度固定的椭圆投影与归一化接触阴影，使转动时不闪。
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
A_MIN, A_MAX = 0.85, 1.18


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


def main():
    os.makedirs(DST, exist_ok=True)
    files = sorted(x for x in os.listdir(SRC) if x.lower().endswith(".jpg"))

    frames, lows, highs, means = {}, [], [], []
    for f in files:
        im = Image.open(os.path.join(SRC, f)).convert("RGB")
        arr = np.asarray(im, dtype=np.float32)
        obj = obj_mask(im.convert("L"))
        m = np.asarray(obj) > 0
        lum = arr.mean(axis=2)
        frames[f] = (arr, obj, lum, m)
        lows.append(np.percentile(lum[m], 20))
        highs.append(np.percentile(lum[m], 90))
        means.append(lum[m].mean())

    ref_lo, ref_hi = float(np.median(lows)), float(np.median(highs))
    print("参考黑场/白场:", round(ref_lo, 1), round(ref_hi, 1))
    print("对齐前 p20 极差", round(max(lows) - min(lows), 1),
          " p90 极差", round(max(highs) - min(highs), 1),
          " 均值极差", round(max(means) - min(means), 1))

    out_means = []
    for f in files:
        arr, obj, lum, m = frames[f]
        lo = np.percentile(lum[m], 20)
        hi = np.percentile(lum[m], 90)
        a = np.clip((ref_hi - ref_lo) / max(1e-3, (hi - lo)), A_MIN, A_MAX)
        b = ref_lo - a * lo
        new_lum = a * lum + b
        gain = np.where(lum > 1, new_lum / np.maximum(lum, 1e-3), 1.0)
        gain = np.clip(gain, 0.7, 1.45)
        out_arr = np.where(m[..., None], np.clip(arr * gain[..., None], 0, 255), arr)

        ef = np.asarray(obj).astype(np.float32)[..., None]
        mix = out_arr * ef + arr * (1 - ef)
        out_means.append(float(new_lum[m].mean()))

        h, w = arr.shape[0], arr.shape[1]
        bbox = base_bbox(obj, h)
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
        fg = Image.fromarray(np.clip(mix, 0, 255).astype(np.uint8), "RGB")
        edge = obj.filter(ImageFilter.GaussianBlur(FEATHER))
        res = Image.composite(fg, bg_rgb, edge)
        res.filter(ImageFilter.UnsharpMask(radius=1.0, percent=20, threshold=3)).save(
            os.path.join(DST, f), quality=96, subsampling=0)
        print("ok", f, "a=", round(a, 3))

    print("对齐后 均值极差", round(max(out_means) - min(out_means), 1))


if __name__ == "__main__":
    main()