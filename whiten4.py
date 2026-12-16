"""纯白底 + 统一地面接触阴影

背景统一为纯白，同时按每帧自身底座轮廓生成参数完全相同的柔和接触阴影，
既保留“落地”的体积感，又不会因为逐帧独立处理而出现阴影跳动。
"""
import os
from PIL import Image, ImageFilter, ImageChops

SRC = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd"
DST = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd_white"
WHITE = (255, 255, 255)

THR_OBJ = 205          # 低于该亮度视为主体
FEATHER = 0.7          # 边缘羽化
SHADOW_DARK = 0.30     # 阴影最深处压暗比例
BAND = 70              # 参与生成阴影的底座轮廓高度
BLUR = 26              # 阴影柔化半径


def bg_to_white(im: Image.Image):
    lum = im.convert("L")
    obj = lum.point(lambda v: 255 if v < THR_OBJ else 0)
    obj = obj.filter(ImageFilter.MaxFilter(3))
    bg_mask = ImageChops.invert(obj).filter(ImageFilter.GaussianBlur(FEATHER))
    return Image.composite(Image.new("RGB", im.size, WHITE), im, bg_mask), obj


def build_shadow(obj: Image.Image) -> Image.Image:
    """由底座轮廓生成柔和接触阴影：返回需要压暗的强度（0=不压暗，255=最暗）。"""
    w, h = obj.size
    px = obj.load()

    ybot = 0
    for y in range(h - 1, -1, -1):
        if any(px[x, y] for x in range(0, w, 3)):
            ybot = y
            break
    y0 = max(0, ybot - BAND)

    band = Image.new("L", (w, h), 0)
    bp = band.load()
    for y in range(y0, min(h, ybot + 3)):
        for x in range(w):
            if px[x, y]:
                bp[x, y] = 255

    band = band.filter(ImageFilter.MaxFilter(5))
    band = band.filter(ImageFilter.GaussianBlur(BLUR))

    # 只保留底部带，避免阴影往上看
    top_cut = max(0, y0 - BLUR // 2)
    if top_cut:
        band.paste(0, (0, 0, w, top_cut))
    band = band.filter(ImageFilter.GaussianBlur(BLUR / 3))
    return band.point(lambda v: int(v * SHADOW_DARK))


def main() -> None:
    os.makedirs(DST, exist_ok=True)
    for f in sorted(x for x in os.listdir(SRC) if x.lower().endswith(".jpg")):
        im = Image.open(os.path.join(SRC, f)).convert("RGB")
        base, obj = bg_to_white(im)
        shadow = build_shadow(obj)
        factor = shadow.point(lambda v: 255 - v).convert("RGB")
        darkened = ImageChops.multiply(base, factor)
        out = Image.composite(darkened, base, ImageChops.invert(obj))
        out = out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=25, threshold=3))
        out.save(os.path.join(DST, f), quality=96, subsampling=0)
        print("ok", f)


if __name__ == "__main__":
    main()