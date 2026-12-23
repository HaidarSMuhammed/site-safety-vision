"""Draw the worker check on test images, and the training and per-class charts. Needs weights/ from train.py."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from PIL import Image, ImageOps

from sitesafety import style
from sitesafety.compliance import workers
from sitesafety.data import NAMES, download, splits

OUT = Path("results")
COLOUR = {"ok": style.AQUA, "missing": style.ORANGE, "unclear": style.GREY}


def caption(w):
    if w.state == "unclear":
        return "not fully visible"
    return "gear ok" if w.state == "ok" else "no " + " / no ".join(g for g, v in w.gear.items() if v is False)


def draw(path, prediction, threshold, file, width=1000):
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    s = width / img.width
    img = img.resize((width, round(img.height * s)), Image.Resampling.LANCZOS)
    keep = prediction["scores"] > threshold
    found = workers(prediction["boxes"][keep].numpy() * s, prediction["scores"][keep].numpy(),
                    [NAMES[i] for i in prediction["labels"][keep]])
    fig = plt.figure(figsize=(img.width / 100, img.height / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.axis("off")
    for w in found:
        x0, y0, x1, y1 = w.box
        c = COLOUR[w.state]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=c, lw=2.5))
        if y1 - y0 > 60:
            ax.text(x0, max(y0 - 4, 14), caption(w), color="white", fontsize=9, weight="bold", va="bottom",
                    bbox=dict(fc=c, ec="none", pad=2))
    ax.set(xlim=(0, img.width), ylim=(img.height, 0))
    fig.savefig(file)
    plt.close(fig)
    return found


def charts(m):
    style.use()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    e = [c["epoch"] for c in m["curve"]]
    ax[0].plot(e, [c["dev_map50"] for c in m["curve"]], color=style.BLUE, label="mAP at IoU 0.5")
    ax[0].plot(e, [c["dev_map"] for c in m["curve"]], color=style.ORANGE, label="mAP at IoU 0.5 to 0.95")
    ax[0].set(title="Dev images during training", xlabel="epoch", ylim=(0, None))
    ax[0].legend()
    rows = sorted(m["test"]["per_class"].items(), key=lambda kv: kv[1])
    ax[1].barh([k.replace("_", " ") for k, _ in rows], [v for _, v in rows], 0.62, color=style.BLUE)
    for i, (_, v) in enumerate(rows):
        ax[1].text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=9)
    ax[1].set(title="Test AP per class (IoU 0.5 to 0.95)", xlim=(0, max(v for _, v in rows) * 1.15 + 0.02))
    ax[1].grid(False)
    fig.tight_layout()
    fig.savefig(OUT / "charts.png", dpi=150)
    plt.close(fig)


def main():
    from sitesafety.model import build
    from train import predict
    m = json.loads((OUT / "metrics.json").read_text())
    charts(m)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths = splits(download())["test"]
    results = [p for p, _ in predict(build("weights").float().to(device), paths, device)]
    folder = OUT / "examples"
    folder.mkdir(exist_ok=True)

    def interest(p):
        keep = p["scores"] > m["threshold"]
        found = workers(p["boxes"][keep].numpy(), p["scores"][keep].numpy(), [NAMES[i] for i in p["labels"][keep]])
        states = [w.state for w in found]
        return -abs(len(states) - 5) + 3 * len(set(states))

    order = sorted(range(len(paths)), key=lambda i: -interest(results[i]))[:24]
    for i in order:
        draw(paths[i], results[i], m["threshold"], folder / f"{paths[i].stem[-20:]}.jpg")


if __name__ == "__main__":
    main()
