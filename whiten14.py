"""纯白底 + 统一椭圆落地阴影

- 全分辨率主体掩膜，背景纯白（边缘 0.7px 羽化，无台阶）。
- 阴影：按该帧底座包围盒生成一个柔化椭圆（径向平方衰减），深度固定 34，
  尺寸随视角自适应，36 帧强度完全一致 → 旋转不闪、边缘无破片。
"""
import os
import numpy as np
from PIL import Image, ImageFilter

SRC = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd"
DST = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd_white"

THR_OBJ = 208
FEATHER = 0.7
DEPTH = 34
W_RATIO = 0.62      # 椭圆半宽 / 底座宽度
H_RATIO = 0.075     # 椭圆半高 / 底座宽度
Y_OFFSET = 0.012    # 椭圆中心相对底线的偏移（比例）


def obj_mask(lum):
    return lum.point(lambda v: 255 if v < THR_OBJ else 0).filter(ImageFilter.MaxFilter(3))


def base_bbox(obj, h):
    """底座（底部 18% 高度内）主体包围盒"""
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


def shadow_layer(bbox, w, h):
    x0, _, x1, y1 = bbox
    cx = (x0 + x1) / 2.0
    bw = max(60.0, x1 - x0)
    rx = bw * W_RATIO
    ry = bw * H_RATIO
    cy = y1 - h * Y_OFFSET

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    falloff = np.clip(1.0 - r, 0.0, 1.0) ** 2.2
    depth = (falloff * DEPTH).astype(np.float32)

    # 轻微模糊，抹掉数值边界
    limg = Image.fromarray(np.clip(255 - depth, 0, 255).astype(np.uint8), "L")
    limg = limg.filter(ImageFilter.GaussianBlur(6))
    return limg


def process(im):
    w, h = im.size
    lum = im.convert("L")
    obj = obj_mask(lum)
    bg = shadow_layer(base_bbox(obj, h), w, h).convert("RGB")
    edge = obj.filter(ImageFilter.GaussianBlur(FEATHER))
    return Image.composite(im, bg, edge)


def main():
    os.makedirs(DST, exist_ok=True)
    for f in sorted(x for x in os.listdir(SRC) if x.lower().endswith(".jpg")):
        im = Image.open(os.path.join(SRC, f)).convert("RGB")
        out = process(im)
        out = out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=22, threshold=3))
        out.save(os.path.join(DST, f), quality=96, subsampling=0)
        print("ok", f)


if __name__ == "__main__":
    main()