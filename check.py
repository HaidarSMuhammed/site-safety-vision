"""Re-score saved weights: the carried-helmet rule, and test images that nearly repeat a training image."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from sitesafety.data import download, splits
from sitesafety.model import build
from train import alarm_counts, average_precision, predict


def thumbnail(path, side=24):
    v = np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("L").resize((side, side)), np.float32).ravel()
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path("results")
    m = json.loads((out / "metrics.json").read_text())
    parts = splits(download())
    seen = np.stack([thumbnail(p) for p in parts["train"] + parts["dev"]])
    test = np.stack([thumbnail(p) for p in parts["test"]])
    similar = test @ seen.T
    top = similar.max(1)
    model = build(a.weights).float().to(device)
    results = predict(model, parts["test"], device)
    fresh = [r for r, s in zip(results, top) if s < 0.9]
    names = [p.name for p in parts["train"] + parts["dev"]]
    m["test"] = average_precision(results)
    m["alarms"] = alarm_counts(results, m["threshold"])
    m["alarms_without_head_rule"] = alarm_counts(results, m["threshold"], head_share=1.0)
    m["repeats"] = {"similarity": 0.9, "test_images_like_a_training_image": len(results) - len(fresh),
                    "histogram": np.histogram(top, np.linspace(0, 1, 21))[0].tolist(),
                    "closest": [[parts["test"][i].name, names[similar[i].argmax()], float(top[i])] for i in np.argsort(-top)[:12]],
                    "test_without_them": average_precision(fresh), "alarms_without_them": alarm_counts(fresh, m["threshold"])}
    (out / "metrics.json").write_text(json.dumps(m, indent=1))
    print(json.dumps({k: m[k] for k in ("alarms", "alarms_without_head_rule", "repeats")}, indent=1))


if __name__ == "__main__":
    main()
