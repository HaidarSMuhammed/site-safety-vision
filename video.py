"""Run detector and tracker on a video and write an annotated animation, a contact sheet and a summary."""
import argparse
import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager

from sitesafety import style
from sitesafety.compliance import workers
from sitesafety.data import NAMES, SIZE
from sitesafety.model import build, decode
from sitesafety.tracking import Tracker

COLOUR = {"ok": style.AQUA, "missing": style.ORANGE, "unclear": style.GREY}


def state(gear):
    return "missing" if False in gear.values() else "ok" if all(v is True for v in gear.values()) else "unclear"


def label(track, gear):
    s = state(gear)
    text = "ok" if s == "ok" else "?" if s == "unclear" else "no " + "/".join(g for g, v in gear.items() if v is False)
    return f"{track.number} {text}"


@torch.no_grad()
def detect(model, frame, device):
    x = torch.from_numpy(cv2.resize(frame, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)).permute(2, 0, 1)[None]
    r = model(pixel_values=x.to(device).float() / 255)
    return decode(r.logits.float().cpu(), r.pred_boxes.float().cpu(), torch.tensor([frame.shape[:2]]))[0]


def draw(frame, tracks, width, font):
    s = width / frame.shape[1]
    img = Image.fromarray(frame).resize((width, round(frame.shape[0] * s)), Image.Resampling.LANCZOS)
    d = ImageDraw.Draw(img)
    for t in tracks:
        gear = t.gear()
        box, colour = t.box * s, COLOUR[state(gear)]
        d.rectangle(tuple(box), outline=colour, width=3)
        place = d.textbbox((box[0], max(box[1] - 17, 0)), label(t, gear), font=font)
        d.rectangle((place[0] - 2, place[1] - 2, place[2] + 3, place[3] + 2), fill=colour)
        d.text((box[0], max(box[1] - 17, 0)), label(t, gear), fill="white", font=font)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="file or URL")
    ap.add_argument("--name", required=True)
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--width", type=int, default=760)
    a = ap.parse_args()
    out = Path("results/video")
    out.mkdir(parents=True, exist_ok=True)
    path = a.source
    if path.startswith("http"):
        Path("data").mkdir(exist_ok=True)
        path = f"data/{a.name}{Path(a.source).suffix}"
        request = urllib.request.Request(a.source, headers={"User-Agent": "site-safety-vision/1.0"})
        with urllib.request.urlopen(request) as r, open(path, "wb") as f:
            f.write(r.read())
    threshold = json.loads(Path("results/metrics.json").read_text())["threshold"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build("weights").float().to(device).eval()
    font = ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold")), 13)

    video = cv2.VideoCapture(path)
    fps = video.get(cv2.CAP_PROP_FPS) or 25
    video.set(cv2.CAP_PROP_POS_MSEC, 1000 * a.start)
    tracker, shown, people, flips_single, flips_tracked, last = Tracker(high=threshold + 0.1), [], [], 0, 0, {}
    every = max(round(fps / 8), 1)
    for n in range(int(a.seconds * fps)):
        good, frame = video.read()
        if not good:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        p = detect(model, frame, device)
        keep = p["scores"] > threshold - 0.1
        found = workers(p["boxes"][keep].numpy(), p["scores"][keep].numpy(), [NAMES[i] for i in p["labels"][keep]])
        tracks = tracker.step(found)
        people.append(len(tracks))
        for t in tracks:                    # how often the verdict changes, per frame and after voting
            now = ({g: v[-1] for g, v in t.votes.items()}, t.gear())
            if t.number in last:
                flips_single += sum(None not in (x, y) and x != y for x, y in zip(now[0].values(), last[t.number][0].values()))
                flips_tracked += sum(None not in (x, y) and x != y for x, y in zip(now[1].values(), last[t.number][1].values()))
            last[t.number] = now
        if n % every == 0:
            shown.append(draw(frame, tracks, a.width, font))
    if not shown:
        raise SystemExit("no frames could be read")
    shown[0].save(out / f"{a.name}.webp", save_all=True, append_images=shown[1:], duration=round(1000 * every / fps),
                  loop=0, quality=60, method=4)
    pick = [shown[i] for i in np.linspace(0, len(shown) - 1, 9).round().astype(int)]
    w, h = pick[0].size
    sheet = Image.new("RGB", (3 * w, 3 * h))
    for i, f in enumerate(pick):
        sheet.paste(f, (i % 3 * w, i // 3 * h))
    sheet.save(out / f"{a.name}.jpg", quality=85)
    summary = {"source": a.source, "frames": len(people), "fps": fps, "tracks": len(last), "mean_people": float(np.mean(people)),
               "verdict_changes_per_frame_basis": flips_single, "verdict_changes_after_voting": flips_tracked}
    (out / f"{a.name}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
