"""对 hd_white 里的图做阴影深度微调，使 36 帧阴影强度完全一致。

只调整背景里已有的阴影深度（=255-亮度），主体像素不动；
按地面区 p10 亮度对齐到 TARGET，迭代两次收敛。
"""
import os
from PIL import Image, ImageFilter

D = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd_white"
TARGET = 231.0
THR_OBJ = 205
CUT = 4


def obj_mask(lum):
    return lum.point(lambda v: 255 if v < THR_OBJ else 0).filter(ImageFilter.MaxFilter(3))


def floor_p10(lum, obj):
    w, h = lum.size
    px, op = lum.load(), obj.load()
    vals = []
    for y in range(int(h * 0.80), h, 2):
        for x in range(0, w, 2):
            if op[x, y] == 0 and px[x, y] > 150:
                vals.append(px[x, y])
    vals.sort()
    return float(vals[int(len(vals) * 0.10)]) if vals else 250.0


def correct(im, f):
    w, h = im.size
    lum = im.convert("L")
    obj = obj_mask(lum)
    px, op = lum.load(), obj.load()
    src = im.load()
    out = Image.new("RGB", (w, h), (255, 255, 255))
    res = out.load()
    for y in range(h):
        for x in range(w):
            if op[x, y]:
                res[x, y] = src[x, y]
                continue
            d = int(round((255 - px[x, y]) * f))
            if d <= CUT:
                continue
            v = 255 - d
            res[x, y] = (v, v, v)
    return out


def main():
    for f in sorted(x for x in os.listdir(D) if x.lower().endswith(".jpg")):
        p = os.path.join(D, f)
        im = Image.open(p).convert("RGB")
        logs = []
        for _ in range(2):
            lum = im.convert("L")
            m = floor_p10(lum, obj_mask(lum))
            fac = (255.0 - TARGET) / max(1e-3, 255.0 - m)
            fac = max(0.6, min(1.8, fac))
            logs.append((round(m, 1), round(fac, 2)))
            im = correct(im, fac)
        im.filter(ImageFilter.UnsharpMask(radius=1.0, percent=18, threshold=3)).save(
            p, quality=96, subsampling=0)
        print("ok", f, logs)


if __name__ == "__main__":
    main()