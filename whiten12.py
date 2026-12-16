"""纯白底 + 统一落地阴影（按各帧自身底座轮廓生成，深度固定）

做法：
1) 全分辨率按亮度阈值取主体掩膜（不缩放、不上采样，边缘干净）。
2) 用主体底部 12% 的轮廓生成阴影模板：垂直压扁到 30%，高斯模糊，强度固定。
   阴影形状随视角变化（跟着底座走），但深度每帧一致 → 旋转不闪。
3) 背景一律纯白；主体原样合成，边缘 0.7px 羽化。
"""
import os
from PIL import Image, ImageFilter, ImageChops

SRC = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd"
DST = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd_white"

THR_OBJ = 208
FEATHER = 0.7
BASE_RATIO = 0.12     # 取主体底部 12% 作为阴影来源
SQUASH = 0.30
BLUR = 22
DEPTH = 26            # 阴影最深灰阶（255-DEPTH）


def obj_mask(lum):
    return lum.point(lambda v: 255 if v < THR_OBJ else 0).filter(ImageFilter.MaxFilter(3))


def bottom_of(obj):
    w, h = obj.size
    px = obj.load()
    for y in range(h - 1, -1, -1):
        if any(px[x, y] for x in range(0, w, 3)):
            return y
    return h - 1


def make_shadow(obj, w, h):
    ybot = bottom_of(obj)
    top = max(0, ybot - int(h * BASE_RATIO))
    blob = obj.crop((0, top, w, h))
    bh = blob.size[1]
    new_h = max(6, int(bh * SQUASH))
    blob = blob.resize((w, new_h), Image.LANCZOS)
    canvas = Image.new("L", (w, h), 0)
    canvas.paste(blob, (0, max(0, min(h - new_h, ybot - int(h * 0.035)))))
    canvas = canvas.filter(ImageFilter.GaussianBlur(BLUR))
    return canvas.point(lambda v: int(v * DEPTH / 255.0))


def process(im):
    w, h = im.size
    lum = im.convert("L")
    obj = obj_mask(lum)
    shadow = make_shadow(obj, w, h)
    bg = ImageChops.invert(shadow).convert("RGB")
    edge = obj.filter(ImageFilter.GaussianBlur(FEATHER))
    out = Image.composite(im, bg, edge)
    return out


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