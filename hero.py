"""Put four of the example images from visualise.py into one overview picture."""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager

from sitesafety import style

SCENES = ["04f9db9bb55f74db9bd5", "e6325a99fca62a476ef7", "701e0976d54c8acd58d6", "3684ea285af1f6eae79c"]
OUT = Path("results")


def font(size, weight="bold"):
    return ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight=weight)), size)


def main():
    m = json.loads((OUT / "metrics.json").read_text())
    w, h, gap, top, foot = 940, 620, 16, 150, 64
    page = Image.new("RGB", (2 * w + 3 * gap, top + 2 * h + gap + foot), style.BG)
    d = ImageDraw.Draw(page)
    d.text((gap, 22), "Is every worker wearing a helmet and a vest?", font=font(44), fill="white")
    x = gap
    for colour, text in ((style.AQUA, "gear ok"), (style.ORANGE, "something missing"), (style.GREY, "not fully visible")):
        d.rectangle((x, 98, x + 26, 124), fill=colour)
        d.text((x + 38, 96), text, font=font(24, "normal"), fill="white")
        x += 70 + d.textlength(text, font=font(24, "normal"))
    for i, name in enumerate(SCENES):
        img = Image.open(OUT / "examples" / f"{name}.jpg")
        s = max(w / img.width, h / img.height)
        img = img.resize((round(img.width * s), round(img.height * s)), Image.Resampling.LANCZOS)
        left, upper = (img.width - w) // 2, (img.height - h) // 2
        page.paste(img.crop((left, upper, left + w, upper + h)), (gap + i % 2 * (w + gap), top + i // 2 * (h + gap)))
    a = m["alarms"]
    text = "200 test images: " + ", ".join(
        f"missing {g} alarms {a[g]['precision']:.0%} correct, {a[g]['recall']:.0%} found" for g in a)
    d.text((gap, page.height - 46), text, font=font(24, "normal"), fill="white")
    page.save(OUT / "hero.jpg", quality=88)


if __name__ == "__main__":
    main()
