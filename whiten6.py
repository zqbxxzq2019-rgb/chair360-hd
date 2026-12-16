"""纯白底 + 保留真实地面阴影（逐帧阴影深度归一）

做法：
1) 全分辨率分离主体与背景；背景统一为纯白基底。
2) 背景像素的“暗度”= 255 - 亮度，即阴影深度。
3) 逐帧统计地面区域平均亮度，按同一目标把阴影深度整体缩放到一致强度后重建。
   → 阴影形状完全来自渲染本身（真实、随角度旋转），强度帧间一致，不会闪。
"""
import os
from PIL import Image, ImageFilter, ImageChops

SRC = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd"
DST = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd_white"
WHITE = (255, 255, 255)

THR_OBJ = 205          # 低于该亮度视为主体
FEATHER = 0.7
TARGET = 232.0         # 归一后地面区域的目标平均亮度（越接近255越淡）
FLOOR_TOP = 0.80       # 统计地面区域：图像高度的下 20%


def floor_stats(lum, obj, w, h):
    """返回地面区域背景像素的 p10 亮度，作为阴影强度代理。"""
    px = lum.load()
    op = obj.load()
    vals = []
    for y in range(int(h * FLOOR_TOP), h, 2):
        for x in range(0, w, 2):
            if op[x, y] == 0:
                vals.append(px[x, y])
    if not vals:
        return 250.0
    vals.sort()
    return vals[int(len(vals) * 0.10)]


def process(im):
    w, h = im.size
    lum = im.convert("L")
    obj = lum.point(lambda v: 255 if v < THR_OBJ else 0).filter(ImageFilter.MaxFilter(3))

    m = floor_stats(lum, obj, w, h)
    k = (255.0 - TARGET) / max(1e-3, (255.0 - m))
    k = max(0.25, min(2.8, k))

    # 背景：按阴影深度重建
    depth = Image.eval(lum, lambda v: 255 - v)
    depth = depth.point(lambda v: int(v * k))
    white_bg = ImageChops.invert(depth).convert("RGB")

    # 主体：保持原始细节
    mask = obj.filter(ImageFilter.GaussianBlur(FEATHER))
    out = Image.composite(im, white_bg, mask)
    return out, m, k


def main():
    os.makedirs(DST, exist_ok=True)
    stats = []
    for f in sorted(x for x in os.listdir(SRC) if x.lower().endswith(".jpg")):
        im = Image.open(os.path.join(SRC, f)).convert("RGB")
        out, m, k = process(im)
        out = out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=25, threshold=3))
        out.save(os.path.join(DST, f), quality=96, subsampling=0)
        stats.append((f, round(m, 1), round(k, 2)))
        print("ok", f, "原地面亮度", round(m, 1), "系数", round(k, 2))
    print("前 6 帧:", stats[:6])


if __name__ == "__main__":
    main()
