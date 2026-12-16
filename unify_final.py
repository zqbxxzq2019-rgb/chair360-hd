"""360 帧背景与光影统一（固定投影 + 轻微曝光对齐）

关键改动：落地投影不再逐帧自适应，而是用 36 帧的**全局中位底座位置与宽度**，
所有帧共用同一块阴影（位置、尺寸、深度完全一致），所以旋转时地面灰阶纹丝不动。
另对本体做极轻的中位亮度对齐（增益钳制 0.95–1.06），只抹平真实曝光漂移。
"""
import os
import numpy as np
from PIL import Image, ImageFilter

SRC = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd"
DST = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd_unified"

THR_OBJ = 205
THR_BODY = 120
FEATHER = 0.7
POOL_DEPTH = 26
CONTACT_GAIN = 0.0
CONTACT_CAP = 0
W_RATIO = 0.56
H_RATIO = 0.105
Y_OFFSET = 0.010
G_MIN, G_MAX = 0.95, 1.06


def obj_mask(lum):
    return lum.point(lambda v: 255 if v < THR_OBJ else 0).filter(ImageFilter.MaxFilter(3))


def base_metrics(obj, h):
    top, w = int(h * 0.82), obj.size[0]
    px = obj.load()
    xs, ys = [], []
    for y in range(top, h):
        for x in range(w):
            if px[x, y]:
                xs.append(x)
                ys.append(y)
    if not xs:
        return (w / 2.0, w * 0.5, h - 20)
    return ((min(xs) + max(xs)) / 2.0, float(max(xs) - min(xs)), float(max(ys)))


def pool_from(cx, bw, ybot, w, h):
    rx, ry = max(60.0, bw) * W_RATIO, max(60.0, bw) * H_RATIO
    cy = ybot - h * Y_OFFSET
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    return (np.clip(1.0 - r, 0.0, 1.0) ** 2.1) * POOL_DEPTH


def main():
    os.makedirs(DST, exist_ok=True)
    files = sorted(x for x in os.listdir(SRC) if x.lower().endswith(".jpg"))

    frames, metas = {}, []
    for f in files:
        im = Image.open(os.path.join(SRC, f)).convert("RGB")
        arr = np.asarray(im, dtype=np.float32)
        obj = obj_mask(im.convert("L"))
        lum = arr.mean(axis=2)
        m = np.asarray(obj) > 0
        frames[f] = (arr, obj, lum, m, im.size)
        metas.append(base_metrics(obj, arr.shape[0]))

    cx = float(np.median([m[0] for m in metas]))
    bw = float(np.median([m[1] for m in metas]))
    ybot = float(np.median([m[2] for m in metas]))
    p50 = float(np.median([float(np.percentile(fr[2][fr[3]], 50)) for fr in frames.values()]))
    print("全局投影 center/width/ybot:", round(cx, 1), round(bw, 1), round(ybot, 1),
          " 参考中位亮度:", round(p50, 1))

    for f in files:
        arr, obj, lum, m, (w, h) = frames[f]
        med = float(np.percentile(lum[m], 50))
        g = float(np.clip(p50 / max(med, 1e-3), G_MIN, G_MAX))
        adj = arr * g

        pool = pool_from(cx, bw, ybot, w, h)
        raw = 255.0 - lum
        band = np.zeros_like(raw)
        band[int(ybot - h * 0.03):, :] = 1.0
        near = np.asarray(obj.filter(ImageFilter.MaxFilter(41))) > 0
        contact = np.where((lum >= THR_BODY) & (lum < 232) & (band > 0) & near,
                           np.clip(raw * CONTACT_GAIN, 0, CONTACT_CAP), 0.0)
        contact = np.asarray(
            Image.fromarray(np.clip(contact, 0, 255).astype(np.uint8), 'L')
            .filter(ImageFilter.GaussianBlur(9)), dtype=np.float32)
        depth = np.maximum(pool, contact)
        depth = np.where(depth < 3, 0, depth)
        bg = np.clip(255 - depth, 0, 255)
        bg_img = Image.fromarray(bg.astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(1.2))
        bg_rgb = Image.merge("RGB", (bg_img, bg_img, bg_img))

        # 地面带内只把足够暗的像素当主体，清掉原渲染残留的灰色影边
        m2 = np.asarray(obj) > 0
        floor_band = np.zeros((h, w), dtype=bool)
        floor_band[int(ybot - h * 0.10):, :] = True
        m2 = m2 & (~floor_band | (lum < 150))
        obj = Image.fromarray((m2 * 255).astype(np.uint8), "L")

        fg = Image.fromarray(np.clip(adj, 0, 255).astype(np.uint8), "RGB")
        edge = obj.filter(ImageFilter.GaussianBlur(FEATHER))
        res = Image.composite(fg, bg_rgb, edge)
        res.filter(ImageFilter.UnsharpMask(radius=1.0, percent=20, threshold=3)).save(
            os.path.join(DST, f), quality=96, subsampling=0)
        print("ok", f, "gain", round(g, 3))

    print("done")


if __name__ == "__main__":
    main()