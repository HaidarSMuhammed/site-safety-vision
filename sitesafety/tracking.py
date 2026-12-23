"""Follow workers through a video and decide about their gear from many frames instead of one."""
from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment

from sitesafety.compliance import GEAR


def iou(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    low, high = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(high - low, 0, None).prod(2)
    size = [(v[:, 2:] - v[:, :2]).prod(1) for v in (a, b)]
    return inter / np.maximum(size[0][:, None] + size[1][None] - inter, 1e-9)


class Track:
    def __init__(self, number, worker, memory):
        self.number, self.box, self.speed = number, np.asarray(worker.box, float), np.zeros(4)
        self.missed, self.hits = 0, 1
        self.votes = {g: deque([worker.gear[g]], memory) for g in GEAR}

    def predict(self):
        return self.box + self.speed

    def update(self, worker):
        box = np.asarray(worker.box, float)
        self.speed = 0.7 * self.speed + 0.3 * (box - self.box) / (self.missed + 1)
        self.box, self.missed, self.hits = box, 0, self.hits + 1
        for g in GEAR:
            self.votes[g].append(worker.gear[g])

    def gear(self, min_votes=5):
        """Majority of the frames in which the gear could be judged; None while there are too few of them."""
        out = {}
        for g, votes in self.votes.items():
            seen = [v for v in votes if v is not None]
            out[g] = None if len(seen) < min_votes else 2 * sum(seen) >= len(seen)
        return out


class Tracker:
    """Two passes as in ByteTrack: confident workers first, then weak ones only for tracks still without a match."""

    def __init__(self, high=0.5, min_iou=0.2, keep=30, confirm=5, memory=45):
        self.high, self.min_iou, self.keep, self.confirm, self.memory = high, min_iou, keep, confirm, memory
        self.tracks, self.count = [], 0

    def _match(self, tracks, found):
        if not tracks or not found:
            return [], tracks, found
        overlap = iou([t.predict() for t in tracks], [w.box for w in found])
        pairs = [(i, j) for i, j in zip(*linear_sum_assignment(-overlap)) if overlap[i, j] >= self.min_iou]
        used_t, used_w = {i for i, _ in pairs}, {j for _, j in pairs}
        return ([(tracks[i], found[j]) for i, j in pairs], [t for i, t in enumerate(tracks) if i not in used_t],
                [w for j, w in enumerate(found) if j not in used_w])

    def step(self, found):
        strong, weak = [w for w in found if w.score >= self.high], [w for w in found if w.score < self.high]
        first, left, new = self._match(self.tracks, strong)
        second, lost, _ = self._match([t for t in left if t.missed < 5], weak)
        for track, worker in first + second:
            track.update(worker)
        for track in lost + [t for t in left if t.missed >= 5]:
            track.missed += 1
            track.box = track.predict()
        for worker in new:
            self.count += 1
            self.tracks.append(Track(self.count, worker, self.memory))
        self.tracks = [t for t in self.tracks if t.missed <= self.keep]
        return [t for t in self.tracks if t.hits >= self.confirm and t.missed == 0]
