"""Fine-tune the detector, choose the epoch and threshold on dev images, and score the test images once."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchmetrics.detection import MeanAveragePrecision

from sitesafety.compliance import GEAR, workers
from sitesafety.data import NAMES, Images, collate, download, splits
from sitesafety.model import build, decode


@torch.no_grad()
def predict(model, paths, device, bs=16):
    model.eval()
    out = []
    for x, y, sizes in DataLoader(Images(paths), bs, collate_fn=collate, num_workers=4):
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            r = model(pixel_values=x.to(device))
        for p, t, s in zip(decode(r.logits.float().cpu(), r.pred_boxes.float().cpu(), sizes), y, sizes):
            b, scale = t["boxes"], s.flip(0).repeat(2)
            truth = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1) * scale
            out.append((p, {"boxes": truth, "labels": t["class_labels"]}))
    return out


def average_precision(results):
    metric = MeanAveragePrecision(class_metrics=True)
    metric.warn_on_many_detections = False
    metric.update(*map(list, zip(*results)))
    m = metric.compute()
    return {"map": m["map"].item(), "map50": m["map_50"].item(), "map_small": m["map_small"].item(),
            "map_large": m["map_large"].item(),
            "per_class": {NAMES[int(c)]: v.item() for c, v in zip(m["classes"], m["map_per_class"])}}


def overlap(a, b):
    low, high = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(high - low, 0, None).prod(2)
    area = lambda v: (v[:, 2:] - v[:, :2]).prod(1)
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)


def alarm_counts(results, threshold, head_share=0.4):
    """Per gear type: alarms on workers whose gear is really missing, against the workers derived from the labels."""
    n = {g: {"tp": 0, "fp": 0, "fn": 0} for g in GEAR}
    for p, t in results:
        keep = p["scores"] > threshold
        found = workers(p["boxes"][keep].numpy(), p["scores"][keep].numpy(), [NAMES[i] for i in p["labels"][keep]],
                        head_share=head_share)
        real = workers(t["boxes"].numpy(), np.ones(len(t["labels"])), [NAMES[i] for i in t["labels"]])
        match = {}
        if found and real:
            iou = overlap(np.stack([w.box for w in found]), np.stack([w.box for w in real]))
            for i, j in sorted(np.ndindex(iou.shape), key=lambda ij: -iou[ij]):
                if iou[i, j] >= 0.5 and i not in match and j not in match.values():
                    match[i] = j
        for g in GEAR:
            alarms = {i for i, w in enumerate(found) if w.gear[g] is False}
            missing = {j for j, w in enumerate(real) if w.gear[g] is False}
            hit = {i for i in alarms if match.get(i) in missing}
            n[g]["tp"] += len(hit)
            n[g]["fp"] += len(alarms) - len(hit)
            n[g]["fn"] += len(missing) - len(hit)
    for c in n.values():
        c["precision"] = c["tp"] / max(c["tp"] + c["fp"], 1)
        c["recall"] = c["tp"] / max(c["tp"] + c["fn"], 1)
        c["f1"] = 2 * c["tp"] / max(2 * c["tp"] + c["fp"] + c["fn"], 1)
    return n


def speed(model, device, reps=100):
    x = torch.rand(1, 3, 640, 640, device=device)
    model.eval()
    times = []
    with torch.no_grad():
        for i in range(reps + 10):
            start = time.perf_counter()
            model(pixel_values=x).logits.sum().item()
            if i >= 10:
                times.append(time.perf_counter() - start)
    return 1000 * float(np.median(times))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="images per split, for a quick check")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    parts = {k: v[:a.limit or None] for k, v in splits(download()).items()}
    print({k: len(v) for k, v in parts.items()}, device, flush=True)
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    model = build().to(device)
    backbone = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    opt = torch.optim.AdamW([{"params": backbone, "lr": a.lr / 10}, {"params": rest, "lr": a.lr}], weight_decay=1e-4)
    loader = DataLoader(Images(parts["train"], augment=True), a.bs, shuffle=True, collate_fn=collate, num_workers=4,
                        drop_last=len(parts["train"]) > a.bs, persistent_workers=True)
    steps = a.epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr / 10, a.lr], total_steps=steps, pct_start=0.05)
    average = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(min(0.999, 1 - 10 / max(steps, 20))), use_buffers=True)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    curve, best, kept, start = [], -1.0, None, time.time()
    for epoch in range(1, a.epochs + 1):
        model.train()
        total = 0.0
        for x, y, _ in loader:
            y = [{k: v.to(device) for k, v in t.items()} for t in y]
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                loss = model(pixel_values=x.to(device), labels=y).loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            scaler.step(opt)
            scaler.update()
            sched.step()
            average.update_parameters(model)
            total += loss.item()
        if epoch % a.eval_every == 0 or epoch == a.epochs:
            m = average_precision(predict(average.module, parts["dev"], device))
            curve.append({"epoch": epoch, "loss": total / len(loader), "dev_map": m["map"], "dev_map50": m["map50"]})
            print(f"epoch {epoch:3d} loss {total / len(loader):.3f} dev mAP {m['map']:.3f} mAP50 {m['map50']:.3f} "
                  f"{time.time() - start:.0f}s", flush=True)
            if m["map"] > best:
                best, kept = m["map"], copy.deepcopy(average.module).cpu()
    minutes = (time.time() - start) / 60

    model = kept.to(device)
    dev = predict(model, parts["dev"], device)
    grid = {t: float(np.mean([c["f1"] for c in alarm_counts(dev, t).values()])) for t in np.arange(0.2, 0.75, 0.05).round(2)}
    threshold = float(max(grid, key=grid.get))
    test = predict(model, parts["test"], device)
    res = {"setup": vars(a), "images": {k: len(v) for k, v in parts.items()}, "minutes": minutes, "curve": curve,
           "threshold": threshold, "dev_f1_by_threshold": {str(k): v for k, v in grid.items()},
           "test": average_precision(test), "alarms": alarm_counts(test, threshold),
           "device": torch.cuda.get_device_name() if device == "cuda" else "cpu", "ms_per_image": speed(model, device),
           "parameters": sum(p.numel() for p in model.parameters())}
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    model.half().save_pretrained("weights")
    print(json.dumps({k: res[k] for k in ("test", "alarms", "threshold", "ms_per_image", "minutes")}, indent=1))


if __name__ == "__main__":
    main()
