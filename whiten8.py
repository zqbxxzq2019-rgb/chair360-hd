"""纯白底 + 保留真实地面阴影（阴影深度归一 + 近白归零）

1) 全分辨率分出主体与背景，背景按“阴影深度 = 255 - 亮度”处理。
2) 逐帧把地面区域 p10 亮度归一至同一目标（233），使阴影强度帧间一致，旋转不闪。
3) 归一后 >=250 的近白一律压成 255，背景保持纯白。
4) 主体像素完全不动，边缘 0.7px 羽化。
"""
import os
from PIL import Image, ImageFilter, ImageChops

SRC = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd"
DST = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd_white"

WHITE = (255, 255, 255)
THR_OBJ = 205
FEATHER = 0.7
TARGET_P10 = 233.0
K_MIN, K_MAX = 0.20, 3.20
WHITE_CUT = 250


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


def process(im):
    w, h = im.size
    lum = im.convert("L")
    obj = obj_mask(lum)
    m = floor_p10(lum, obj, w, h)
    k = (255.0 - TARGET_P10) / max(1e-3, (255.0 - m))
    k = max(K_MIN, min(K_MAX, k))

    depth = lum.point(lambda v: int((255 - v) * k))
    depth = depth.point(lambda v: 0 if 255 - v >= WHITE_CUT else v)
    white_bg = ImageChops.invert(depth).convert("RGB")

    mask = obj.filter(ImageFilter.GaussianBlur(FEATHER))
    out = Image.composite(im, white_bg, mask)
    return out, m, k


def main():
    os.makedirs(DST, exist_ok=True)
    for f in sorted(x for x in os.listdir(SRC) if x.lower().endswith(".jpg")):
        im = Image.open(os.path.join(SRC, f)).convert("RGB")
        out, m, k = process(im)
        out = out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=25, threshold=3))
        out.save(os.path.join(DST, f), quality=96, subsampling=0)
        print("ok", f, round(m, 1), round(k, 2))


if __name__ == "__main__":
    main()