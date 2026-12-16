"""纯白底 + 合成统一接触阴影（高柔化椭圆）

逐帧渲染出的地面投影强度差异达 12 级亮度，直接保留会闪；这里统一白底，
再按每帧底座范围生成参数完全一致的高柔化椭圆阴影，保证旋转时稳定且仍有落地感。
"""
import os
from PIL import Image, ImageFilter, ImageChops, ImageDraw

SRC = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd"
DST = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd_white"
WHITE = (255, 255, 255)

THR_OBJ = 205
FEATHER = 0.7

DARK = 0.20        # 阴影峰值压暗比例
RX_RATIO = 0.55    # 椭圆半宽 / 底座跨度
SQUASH = 0.20      # 椭圆高宽比
CANVAS = 220       # 小画布尺寸（先在小图上柔化再放大，过渡更顺）


def bg_to_white(im):
    lum = im.convert("L")
    obj = lum.point(lambda v: 255 if v < THR_OBJ else 0).filter(ImageFilter.MaxFilter(3))
    bg = ImageChops.invert(obj).filter(ImageFilter.GaussianBlur(FEATHER))
    white = Image.new("RGB", im.size, WHITE)
    return Image.composite(white, im, bg), obj


def base_metrics(obj):
    w, h = obj.size
    px = obj.load()
    ybot = 0
    for y in range(h - 1, -1, -1):
        if any(px[x, y] for x in range(0, w, 3)):
            ybot = y
            break
    xmin, xmax = w, 0
    for y in range(max(0, ybot - 80), min(h, ybot + 1)):
        for x in range(w):
            if px[x, y]:
                xmin = min(xmin, x)
                xmax = max(xmax, x)
    if xmax <= xmin:
        xmin, xmax = int(w * 0.3), int(w * 0.7)
    return xmin, xmax, ybot


def shadow_layer(size, xmin, xmax, ybot):
    w, h = size
    span = xmax - xmin
    rx = span * RX_RATIO
    ry = rx * SQUASH

    small = Image.new("L", (CANVAS, CANVAS), 0)
    d = ImageDraw.Draw(small)
    pad = CANVAS * 0.14
    d.ellipse([pad, pad, CANVAS - pad, CANVAS - pad], fill=255)
    small = small.filter(ImageFilter.GaussianBlur(CANVAS * 0.16))

    box_w = int(rx * 2)
    box_h = int(ry * 2)
    patch = small.resize((max(4, box_w), max(4, box_h)), Image.BICUBIC)
    patch = patch.filter(ImageFilter.GaussianBlur(6))

    layer = Image.new("L", (w, h), 0)
    left = int((xmin + xmax) / 2 - box_w / 2)
    top = int(ybot - box_h * 0.62)
    layer.paste(patch, (left, top), patch)
    return layer.point(lambda v: int(v * DARK))


def main():
    os.makedirs(DST, exist_ok=True)
    for f in sorted(x for x in os.listdir(SRC) if x.lower().endswith(".jpg")):
        im = Image.open(os.path.join(SRC, f)).convert("RGB")
        base, obj = bg_to_white(im)
        xmin, xmax, ybot = base_metrics(obj)
        sh = shadow_layer(im.size, xmin, xmax, ybot)
        factor = sh.point(lambda v: 255 - v).convert("RGB")
        out = Image.composite(ImageChops.multiply(base, factor), base, ImageChops.invert(obj))
        out = out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=25, threshold=3))
        out.save(os.path.join(DST, f), quality=96, subsampling=0)
        print("ok", f, xmin, xmax, ybot)


if __name__ == "__main__":
    main()
