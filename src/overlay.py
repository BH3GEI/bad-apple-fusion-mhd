# Side panels for the 3840x2160 master (4:3 picture 2880x2160 centred; panels live in the 480 px black bars).
# usage: python overlay.py label.png          -> static RGBA layer (left legend + right colour bar)
#        python overlay.py --readouts telemetry.json out.rgb   -> raw RGBA frames (480x560) of the live readouts
import sys, json, math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, BAR = 3840, 2160, 480
FD = os.environ.get('FONT_DIR', '/System/Library/Fonts')
FT = os.path.join(FD, 'Hiragino Sans GB.ttc')
f_big = ImageFont.truetype(FT, 92, index=1)
f_mid = ImageFont.truetype(FT, 64, index=1)
f_sm = ImageFont.truetype(FT, 48, index=0)
f_xs = ImageFont.truetype(FT, 42, index=0)
WH = (238, 238, 238, 255)
GR = (165, 165, 172, 255)
PK = (242, 108, 196, 255)
BL = (150, 200, 255, 255)
LN = (215, 205, 255, 255)
DK = (120, 105, 150, 255)

# same stops as run.py (log10 T from 0.25 to 50 keV)
T_LO, T_HI = 0.25, 50.0
STOPS = [(0.00, 3, 2, 9), (0.10, 20, 5, 28), (0.25, 92, 14, 82), (0.40, 196, 46, 146), (0.52, 242, 108, 196),
         (0.64, 156, 122, 255), (0.76, 92, 166, 255), (0.88, 192, 226, 255), (1.00, 255, 255, 255)]


def pal(x):
    for a, b in zip(STOPS, STOPS[1:]):
        if x <= b[0]:
            w = (x - a[0]) / (b[0] - a[0])
            return tuple(int(a[i] + w * (b[i] - a[i])) for i in (1, 2, 3))
    return STOPS[-1][1:]


def static(out):
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    x = 36

    def line(y, text, font, fill, dx=0):
        d.text((x + dx, y), text, font=font, fill=fill)
        return y + font.size + 22

    y = 90
    y = line(y, 'D-T 核聚变', f_big, BL)
    y = line(y, '磁流体仿真', f_mid, WH)
    y += 70
    y = line(y, '暗区', f_mid, DK)
    y = line(y, '= 冷燃料', f_mid, WH)
    y = line(y, '（约百万度）', f_sm, GR)
    y += 50
    y = line(y, '剪影处', f_mid, WH)
    y = line(y, '= 外加能量加热', f_sm, GR)
    y += 50
    y = line(y, '粉紫', f_mid, PK)
    y = line(y, '= 中温区', f_sm, GR)
    y = line(y, '（约千万度）', f_sm, GR)
    y += 50
    y = line(y, '炽蓝白', f_mid, BL)
    y = line(y, '= 上亿度', f_sm, GR)
    y = line(y, '  聚变燃烧核心', f_sm, GR)
    y += 50
    y = line(y, '细纹', f_mid, LN)
    y = line(y, '= 磁力线', f_sm, GR)
    y = line(y, '（挤压与重联）', f_sm, GR)
    d.text((x, H - 170), '二维电阻磁流体', font=f_xs, fill=GR)
    d.text((x, H - 110), '+ D-T 聚变计算', font=f_xs, fill=GR)

    x0 = W - BAR + 36
    d.text((x0, 90), '温度', font=f_big, fill=WH)
    top, bot, bw = 250, 1180, 64
    for yy in range(top, bot + 1):
        xv = (bot - yy) / (bot - top)
        d.line([(x0, yy), (x0 + bw, yy)], fill=pal(xv) + (255,))
    d.rectangle([x0, top, x0 + bw, bot], outline=(110, 110, 110, 255), width=3)
    for T, l1, l2 in ((50, '≥50 keV', '5.8 亿度'), (10, '10 keV', '1.2 亿度'), (1, '1 keV', '1160 万度'),
                      (0.25, '≤0.25 keV', '290 万度')):
        xv = math.log10(T / T_LO) / math.log10(T_HI / T_LO)
        yy = bot - (bot - top) * xv
        d.line([(x0 + bw, yy), (x0 + bw + 20, yy)], fill=GR, width=4)
        d.text((x0 + bw + 28, yy - 52), l1, font=f_sm, fill=WH)
        d.text((x0 + bw + 28, yy + 2), l2, font=f_xs, fill=GR)
    im.save(out)


RW, RH = 480, 820


def readouts(tele_path, out):
    tele = json.load(open(tele_path))
    pdmax = max(r['Pdrive_W_per_m'] for r in tele)
    fm = ImageFont.truetype(FT, 46, index=1)
    fs = ImageFont.truetype(FT, 40, index=0)
    with open(out, 'wb') as fo:
        for r in tele:
            im = Image.new('RGBA', (RW, RH), (0, 0, 0, 255))
            d = ImageDraw.Draw(im)
            x, y = 36, 10
            d.text((x, y), '峰值温度', font=fs, fill=GR); y += 54
            d.text((x, y), f"{r['Tmax_1e8K']:.2f} 亿度", font=fm, fill=BL); y += 60
            d.text((x, y), f"({r['Tmax_keV']:.1f} keV)", font=fs, fill=GR); y += 74
            d.text((x, y), '最强磁场', font=fs, fill=GR); y += 54
            d.text((x, y), f"{r['Bmax_T'] / 1e4:.1f} 万特斯拉", font=fm, fill=LN); y += 84
            d.text((x, y), '聚变功率 / 加热', font=fs, fill=GR); y += 54
            if r['Pdrive_W_per_m'] >= 0.02 * pdmax:
                d.text((x, y), f"Q = {r['Q']:.2f}", font=fm, fill=WH); y += 84
            else:
                d.text((x, y), 'Q = —', font=fm, fill=WH); y += 58
                d.text((x, y), '（加热功率≈0）', font=fs, fill=GR); y += 74
            d.text((x, y), '磁场散度残差', font=fs, fill=GR); y += 54
            d.text((x, y), f"{r['divB_norm_mean']:.1e}", font=fm, fill=WH); y += 84
            d.text((x, y), f"帧 {r['f']}", font=fs, fill=GR)
            fo.write(im.tobytes())
    print(len(tele), 'readout frames')


if __name__ == '__main__':
    if sys.argv[1] == '--readouts':
        readouts(sys.argv[2], sys.argv[3])
    else:
        static(sys.argv[1])
