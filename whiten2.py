import os
from PIL import Image, ImageDraw, ImageFilter

SRC = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd"
DST = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd_white"

WHITE = (255, 255, 255)


def bg_key(im: Image.Image, block: int = 8, thr: int = 200) -> Image.Image:
    """把与画布边缘连通的亮区（含渐变与浅投影）统一成纯白。"""
    w, h = im.size
    small = im.convert("L").resize((max(1, w // block), max(1, h // block)), Image.BILINEAR)
    sw, sh = small.size
    bw = small.point(lambda v: 255 if v >= thr else 0)
    px = bw.load()
    seeds = []
    for x in range(0, sw, max(1, sw // 14)):
        seeds.append((x, 0)); seeds.append((x, sh - 1))
    for y in range(0, sh, max(1, sh // 14)):
        seeds.append((0, y)); seeds.append((sw - 1, y))
    for s in seeds:
        if px[s[0], s[1]] == 255:
            ImageDraw.floodfill(bw, s, 128, thresh=0)

    mask_small = bw.point(lambda v: 255 if v in (128, 255) else 0)
    mask = mask_small.resize((w, h), Image.BILINEAR).filter(ImageFilter.GaussianBlur(1.0))
    white = Image.new("RGB", (w, h), WHITE)
    return Image.composite(white, im, mask)


def kill_ground_shadow(im: Image.Image, dark: int = 120, margin: int = 5) -> Image.Image:
    """把椅子最低暗部以下的残余地面投影也刷成纯白，杜绝旋转时的地面闪动。"""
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

    out = im.copy()
    op = out.load()
    for x in range(w):
        start = (ymax[x] + margin) if ymax[x] else 0
        for y in range(start, h):
            op[x, y] = WHITE
    return out


def main() -> None:
    os.makedirs(DST, exist_ok=True)
    files = sorted(f for f in os.listdir(SRC) if f.lower().endswith(".jpg"))
    for f in files:
        im = Image.open(os.path.join(SRC, f)).convert("RGB")
        out = bg_key(im)
        out = kill_ground_shadow(out)
        out = out.filter(ImageFilter.UnsharpMask(radius=1.1, percent=30, threshold=2))
        out.save(os.path.join(DST, f), quality=96, subsampling=0)
        print("ok", f)


if __name__ == "__main__":
    main()