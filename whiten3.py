"""纯白底统一（高保真边缘版）

思路：
1) 全分辨率按亮度判定主体，不上采样低分辨率掩膜，避免 8px 台阶。
2) 主体掩膜外扩 1px 保住抗锯齿边，再 0.7px 高斯羽化，得到干净的一像素过渡。
3) 地面投影按列计算切割线，并对切割线做中值平滑 + 垂直羽化，消除硬台阶。
"""
import os
from PIL import Image, ImageFilter, ImageChops

SRC = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd"
DST = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd_white"
WHITE = (255, 255, 255)

THR_OBJ = 205      # 比该亮度暗视为主体
EDGE_FEATHER = 0.7


def bg_to_white(im: Image.Image) -> Image.Image:
    lum = im.convert("L")
    obj = lum.point(lambda v: 255 if v < THR_OBJ else 0)
    obj = obj.filter(ImageFilter.MaxFilter(3))           # 外扩 1px，保住边缘像素
    bg_mask = ImageChops.invert(obj).filter(ImageFilter.GaussianBlur(EDGE_FEATHER))
    return Image.composite(Image.new("RGB", im.size, WHITE), im, bg_mask)


def smooth(vals, radius=10):
    n = len(vals)
    out = []
    for i in range(n):
        seg = sorted(vals[max(0, i - radius): min(n, i + radius + 1)])
        out.append(seg[len(seg) // 2])
    return out


def kill_ground_shadow(im: Image.Image, dark: int = 120, margin: int = 2, feather: int = 2) -> Image.Image:
    w, h = im.size
    lum = im.convert("L")
    px = lum.load()
    ymax = [0] * w
    for y in range(h - 1, -1, -1):
        for x in range(w):
            if ymax[x] == 0 and px[x, y] < dark:
                ymax[x] = y
        if all(ymax):
            break

    line = smooth(ymax, radius=12)
    out = im.copy()
    op = out.load()
    for x in range(w):
        base = line[x] if line[x] else 0
        for k in range(feather):                       # 上缘羽化
            y = base + margin + k
            if y >= h:
                break
            a = (k + 1) / feather
            r, g, b = op[x, y]
            op[x, y] = (round(r + (255 - r) * a), round(g + (255 - g) * a), round(b + (255 - b) * a))
        for y in range(base + margin + feather, h):
            op[x, y] = WHITE
    return out


def main() -> None:
    os.makedirs(DST, exist_ok=True)
    for f in sorted(x for x in os.listdir(SRC) if x.lower().endswith(".jpg")):
        im = Image.open(os.path.join(SRC, f)).convert("RGB")
        out = kill_ground_shadow(bg_to_white(im))
        out = out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=25, threshold=3))
        out.save(os.path.join(DST, f), quality=96, subsampling=0)
        print("ok", f)


if __name__ == "__main__":
    main()