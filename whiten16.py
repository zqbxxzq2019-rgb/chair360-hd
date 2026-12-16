"""纯白底 + 落地阴影（统一椭圆投影 + 归一化接触阴影）

1) 主体掩膜（亮度 < 205）全分辨率提取，边缘 0.7px 羽化，无台阶。
2) 阴影由两部分取 max 组合：
   - 椭圆投影：按该帧底座包围盒自适应，峰值灰阶 46，径向 1.7 次衰减，每帧一致；
   - 接触阴影：取原渲染里脚轮下方的暗接触（255-亮度 归一化，封顶 42），
     形状自然、深度统一，不再逐帧跳变。
3) 背景一律 255 纯白，36 帧一致，旋转无闪烁。
"""
import os
import numpy as np
from PIL import Image, ImageFilter

SRC = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd"
DST = r"D:\Users\User\Doubao\chats\2026-12-15\new-chat\xr\hd_white"

THR_OBJ = 205
THR_BODY = 120          # 低于此视为椅体本身，不纳入接触阴影统计
FEATHER = 0.7
POOL_DEPTH = 46
CONTACT_GAIN = 1.5
CONTACT_CAP = 42
W_RATIO = 0.50
H_RATIO = 0.085
Y_OFFSET = 0.012


def obj_mask(lum):
    return lum.point(lambda v: 255 if v < THR_OBJ else 0).filter(ImageFilter.MaxFilter(3))


def base_bbox(obj, h):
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


def pool_depth(bbox, w, h):
    x0, _, x1, y1 = bbox
    cx = (x0 + x1) / 2.0
    bw = max(60.0, float(x1 - x0))
    rx, ry = bw * W_RATIO, bw * H_RATIO
    cy = y1 - h * Y_OFFSET
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    f = np.clip(1.0 - r, 0.0, 1.0) ** 1.7
    return f * POOL_DEPTH


def process(im):
    w, h = im.size
    lum = im.convert("L")
    obj = obj_mask(lum)
    bbox = base_bbox(obj, h)

    pool = pool_depth(bbox, w, h)

    lum_np = np.asarray(lum, dtype=np.float32)
    raw = 255.0 - lum_np
    band = np.zeros_like(raw)
    y_from = int(bbox[1] - h * 0.03)
    band[y_from:, :] = 1.0
    contact = np.where(
        (lum_np >= THR_BODY) & (band > 0),
        np.clip(raw * CONTACT_GAIN, 0, CONTACT_CAP),
        0.0,
    )

    depth = np.maximum(pool, contact)
    depth = np.where(depth < 3, 0, depth)
    bg = Image.fromarray(np.clip(255 - depth, 0, 255).astype(np.uint8), "L")
    bg = bg.filter(ImageFilter.GaussianBlur(1.2)).convert("RGB")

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