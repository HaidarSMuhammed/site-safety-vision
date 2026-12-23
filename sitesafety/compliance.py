"""Turn raw detections into a statement per worker: helmet on, helmet missing, or not visible."""
from dataclasses import dataclass, field

import numpy as np

GEAR = {"helmet": ("helmet", "no_helmet"), "vest": ("vest", "no_vest")}


@dataclass
class Worker:
    box: np.ndarray
    score: float
    gear: dict = field(default_factory=dict)     # gear name -> True, False or None (not visible)

    @property
    def state(self):
        if False in self.gear.values():
            return "missing"
        return "ok" if all(v is True for v in self.gear.values()) else "unclear"


def inside(items, person):
    """Share of each item box that lies inside the person box."""
    low, high = np.maximum(items[:, :2], person[:2]), np.minimum(items[:, 2:], person[2:])
    area = (items[:, 2:] - items[:, :2]).prod(1)
    return np.clip(high - low, 0, None).prod(1) / np.maximum(area, 1e-9)


def workers(boxes, scores, labels, min_inside=0.6, head_share=0.4):
    """labels are class names. Every gear box belongs to at most one worker: the one that contains it best,
    and the smallest of them on a tie, because a person in front is not hidden by a larger box behind.
    A helmet counts as worn only if its centre is in the top head_share of the person box: people carry helmets too."""
    labels = np.asarray(labels)
    people = np.flatnonzero(labels == "person")
    out = [Worker(boxes[i], float(scores[i]), {g: None for g in GEAR}) for i in people]
    if not out:
        return out
    area = np.array([(w.box[2:] - w.box[:2]).prod() for w in out])
    for gear, (yes, no) in GEAR.items():
        best = {}
        items = np.flatnonzero((labels == yes) | (labels == no))
        if not len(items):
            continue
        cover = np.stack([inside(boxes[items], w.box) for w in out], 1)
        for row, i in zip(cover, items):
            if row.max() < min_inside:
                continue
            owner = min(np.flatnonzero(row > row.max() - 0.05), key=lambda k: area[k])
            top, bottom = out[owner].box[[1, 3]]
            if labels[i] == "helmet" and boxes[i, [1, 3]].mean() > top + head_share * (bottom - top):
                continue
            if scores[i] > best.get(owner, (0, None))[0]:
                best[owner] = (float(scores[i]), labels[i] == yes)
        for owner, (_, worn) in best.items():
            out[owner].gear[gear] = bool(worn)
    return out
