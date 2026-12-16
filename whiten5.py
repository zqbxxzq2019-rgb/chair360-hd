"""纯白底 + 统一椭圆接触阴影

背景统一为纯白；阴影不再是逐帧原始投影，而是按每帧底座的外接范围生成同参数的柔和椭圆，
保证旋转时阴影形状与强度完全稳定。
"""
import os
from PIL import Image, ImageFilter, ImageChops, ImageDraw

SRC = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd"
DST = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd_white"
WHITE = (255, 255, 255)

THR_OBJ = 205
FEATHER = 0.7
DARK = 0.26        # 最深处压暗比例
SQUASH = 0.15      # 椭圆压扁比（透视）
SOFT = 0.85        # 柔化强度（相对半径）


def bg_to_white(im):
    lum = im.convert("L")
    obj = lum.point(lambda v: 255 if v < THR_OBJ else 0).filter(ImageFilter.MaxFilter(3))
    bg_mask = ImageChops.invert(obj).filter(ImageFilter.GaussianBlur(FEATHER))
    return Image.composite(Image.new("RGB", im.size, WHITE), im, bg_mask), obj


def build_shadow(obj):
    w, h = obj.size
    px = obj.load()

    ybot = 0
    for y in range(h - 1, -1, -1):
        if any(px[x, y] for x in range(0, w, 3)):
            ybot = y
            break

    xmin, xmax = w, 0
    band_top = max(0, ybot - 90)
    for y in range(band_top, min(h, ybot + 1)):
        for x in range(w):
            if px[x, y]:
                xmin = min(xmin, x)
                xmax = max(xmax, x)
    if xmax <= xmin:
        xmin, xmax = int(w * 0.25), int(w * 0.75)

    cx = (xmin + xmax) / 2
    rx = (xmax - xmin) / 2 * 0.96
    ry = rx * SQUASH

    layer = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(layer)
    d.ellipse([cx - rx, ybot - ry * 0.55, cx + rx, ybot + ry * 0.85], fill=255)
    layer = layer.filter(ImageFilter.GaussianBlur(rx * SOFT / 3))
    return layer.point(lambda v: int(v * DARK))


def main():
    os.makedirs(DST, exist_ok=True)
    for f in sorted(x for x in os.listdir(SRC) if x.lower().endswith(".jpg")):
        im = Image.open(os.path.join(SRC, f)).convert("RGB")
        base, obj = bg_to_white(im)
        sh = build_shadow(obj)
        factor = sh.point(lambda v: 255 - v).convert("RGB")
        out = Image.composite(ImageChops.multiply(base, factor), base, ImageChops.invert(obj))
        out = out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=25, threshold=3))
        out.save(os.path.join(DST, f), quality=96, subsampling=0)
        print("ok", f)


if __name__ == "__main__":
    main()