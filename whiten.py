import os
from PIL import Image, ImageDraw, ImageFilter

SRC = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd"
DST = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd_white"


def white_key(im: Image.Image, block: int = 8, thr: int = 246) -> Image.Image:
    w, h = im.size
    small = im.convert("L").resize((max(1, w // block), max(1, h // block)), Image.BILINEAR)
    sw, sh = small.size
    # 二值：亮区=255（候选背景），暗区=0（主体）
    bw = small.point(lambda v: 255 if v >= thr else 0)
    # 从四角与边缘向内 flood fill 背景连通区，标记为 128
    px = bw.load()
    seeds = []
    for x in range(0, sw, max(1, sw // 12)):
        seeds.append((x, 0))
        seeds.append((x, sh - 1))
    for y in range(0, sh, max(1, sh // 12)):
        seeds.append((0, y))
        seeds.append((sw - 1, y))
    for s in seeds:
        if px[s[0], s[1]] == 255:
            ImageDraw.floodfill(bw, s, 128, thresh=0)

    # 背景掩膜：flood 区域(128) + 极亮(255) 都算背景
    mask_small = bw.point(lambda v: 255 if v in (128, 255) else 0)
    mask = mask_small.resize((w, h), Image.BILINEAR).filter(ImageFilter.GaussianBlur(1.2))
    white = Image.new("RGB", (w, h), (255, 255, 255))
    return Image.composite(white, im, mask)


def main() -> None:
    os.makedirs(DST, exist_ok=True)
    files = sorted(f for f in os.listdir(SRC) if f.lower().endswith(".jpg"))
    for f in files:
        src = os.path.join(SRC, f)
        im = Image.open(src).convert("RGB")
        out = white_key(im)
        im2 = out.filter(ImageFilter.UnsharpMask(radius=1.2, percent=35, threshold=2))
        im2.save(os.path.join(DST, f), quality=96, subsampling=0)
        print("ok", f)


if __name__ == "__main__":
    main()