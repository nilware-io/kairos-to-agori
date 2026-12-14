"""Social preview image (1200x630) for the kairos web app -> public/og.png
    .venv/bin/python canvas/web/app/make_og.py
Shows the idea: the adult's voice (blue) and KAIROS' (amber) on a timeline, and the "canvas" of future
slots that grow in size with distance from now (the model's geometry)."""
from pathlib import Path
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1200, 630
OUT = Path(__file__).resolve().parent / "public/og.png"
FONTS = Path("/mnt/c/Windows/Fonts")
def font(name, size, fallback="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
    p = FONTS / name
    return ImageFont.truetype(str(p if p.exists() else fallback), size)

# background: deep blue-violet vertical gradient
y = np.linspace(0, 1, H)[:, None, None]
top, bot = np.array([14, 18, 38]), np.array([30, 22, 58])
bg = (top * (1 - y) + bot * y).repeat(W, 1).astype(np.uint8)
img = Image.fromarray(bg, "RGB")
d = ImageDraw.Draw(img, "RGBA")

# timeline area
x0, x1, now = 70, 1130, 760
ya, yk = 395, 505                                   # adult / KAIROS lanes
rng = np.random.default_rng(7)

def wave(lane_y, segs, color, amp):
    for a, b in segs:
        xs = np.arange(a, b, 3)
        env = np.sin(np.linspace(0, math.pi, len(xs))) ** 0.6
        for x, e in zip(xs, env):
            h = amp * e * (0.35 + 0.65 * abs(rng.standard_normal()) / 1.6)
            d.rounded_rectangle([x, lane_y - h, x + 1.6, lane_y + h], 1, fill=color)

wave(ya, [(x0, 300), (330, 520), (600, 700)], (96, 165, 250, 255), 34)
wave(yk, [(525, 595), (705, now)], (251, 191, 36, 255), 30)

# "now" line
d.line([now, 330, now, 570], fill=(255, 255, 255, 170), width=2)
d.text((now, 314), "τώρα", font=font("segoeuib.ttf", 20), fill=(255, 255, 255, 200), anchor="mb")

# canvas: future slots with power-of-two sizes (as the geometry), fading with distance
x, s, unit = now + 6, 1, 9
while x < x1:
    w = s * unit
    for lane_y, col in ((ya, (96, 165, 250)), (yk, (251, 191, 36))):
        alpha = int(150 * max(0.18, 1 - (x - now) / (x1 - now)))
        d.rounded_rectangle([x, lane_y - 30, min(x + w - 4, x1), lane_y + 30], 6,
                            outline=col + (alpha,), width=2, fill=col + (alpha // 6,))
    x += w
    s = min(s * 2, 16)

# soft glow on the waveforms
glow = img.filter(ImageFilter.GaussianBlur(10))
img = Image.blend(img, glow, 0.25)
d = ImageDraw.Draw(img, "RGBA")

# text
d.text((70, 70), "ΚΑΙΡΟΣ", font=font("segoeuib.ttf", 96), fill=(255, 255, 255))
d.text((74, 190), "ένα παιδί που ακούει και μιλάει ταυτόχρονα", font=font("segoeui.ttf", 36), fill=(203, 213, 245))
d.text((74, 245), "full-duplex φωνή στα ελληνικά · μόνο ήχος · τρέχει στον browser (WebGPU)",
       font=font("segoeui.ttf", 24), fill=(160, 170, 210))
# legend
lf = font("segoeuib.ttf", 20)
d.text((x0, ya - 48), "ενήλικας", font=lf, fill=(147, 197, 253), anchor="lb")
d.text((x0 + 455, yk - 40), "το αγόρι", font=lf, fill=(252, 211, 77), anchor="lb")
d.text((x1, 590), "καμβάς του μέλλοντος →", font=lf, fill=(200, 200, 230), anchor="rb")
d.text((70, 590), "kairos-lite · MIT", font=font("segoeui.ttf", 20), fill=(140, 150, 190), anchor="lb")
img.save(OUT, optimize=True)
print(OUT, OUT.stat().st_size)
