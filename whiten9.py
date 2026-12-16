"""纯白底 + 保留真实地面阴影（阴影区归一，其余归零）

- 全分辨率分离主体/背景。
- 阴影深度 = 255 - 亮度；只有在“地面带”（底线以上 6% 高度起，带 60px 渐入）内按 k 缩放，
  让 36 帧的阴影强度一致；地面带以外不做缩放。
- 深度 <= 6 的浅灰（含棚拍背景渐变、暗角）直接归零 → 纯白。
- 主体像素不动，边缘 0.7px 羽化。
"""
import os
from PIL import Image, ImageFilter, ImageChops

SRC = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd"
DST = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd_white"

THR_OBJ = 205
FEATHER = 0.7
TARGET_P10 = 233.0
K_MIN, K_MAX = 0.20, 3.40
CUT_DEPTH = 6          # 深度低于该值视为噪声/背景渐变，直接归零
FADE = 60              # 地面带渐入高度


def obj_mask(lum):
    return lum.point(lambda v: 255 if v < THR_OBJ else 0).filter(ImageFilter.MaxFilter(3))


def floor_p10(lum, obj, w, h):
    px, op = lum.load(), obj.load()
    vals = []
    for y in range(int(h * 0.80), h, 2):
        for x in range(0, w, 2):
            if op[x, y] == 0 and px[x, y] > 150:
                vals.append(px[x, y])
    if not vals:
        return 250.0
    vals.sort()
    return float(vals[int(len(vals) * 0.10)])


def bottom_of(obj):
    w, h = obj.size
    px = obj.load()
    for y in range(h - 1, -1, -1):
        if any(px[x, y] for x in range(0, w, 3)):
            return y
    return h - 1


def process(im):
    w, h = im.size
    lum = im.convert("L")
    obj = obj_mask(lum)
    m = floor_p10(lum, obj, w, h)
    k = max(K_MIN, min(K_MAX, (255.0 - TARGET_P10) / max(1e-3, (255.0 - m))))

    ybot = bottom_of(obj)
    band_top = max(0, ybot - int(h * 0.06) - FADE)
    band_full = max(0, ybot - int(h * 0.06))

    px = lum.load()
    src = im.load()
    mask = obj.load()
    out = Image.new("RGB", (w, h), (255, 255, 255))
    op = out.load()

    for y in range(h):
        if y < band_top:
            wgt = 0.0
        elif y < band_full:
            wgt = (y - band_top) / float(FADE)
        else:
            wgt = 1.0
        kk = 1.0 + (k - 1.0) * wgt
        for x in range(w):
            if mask[x, y]:
                op[x, y] = src[x, y]           # 主体保持原样
                continue
            d = int((255 - px[x, y]) * kk)
            if d <= CUT_DEPTH:
                continue                       # 纯白
            v = 255 - d
            op[x, y] = (v, v, v)

    edge = obj.filter(ImageFilter.GaussianBlur(FEATHER))
    return Image.composite(im, out, edge), m, k


def main():
    os.makedirs(DST, exist_ok=True)
    for f in sorted(x for x in os.listdir(SRC) if x.lower().endswith(".jpg")):
        im = Image.open(os.path.join(SRC, f)).convert("RGB")
        out, m, k = process(im)
        out = out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=22, threshold=3))
        out.save(os.path.join(DST, f), quality=96, subsampling=0)
        print("ok", f, round(m, 1), round(k, 2))


if __name__ == "__main__":
    main()