"""Construction-PPE images with boxes in pixel coordinates."""
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip"
NAMES = ["helmet", "gloves", "vest", "boots", "goggles", "person", "no_helmet", "no_goggles", "no_gloves",
         "no_boots", "forklift", "no_vest"]
SIZE = 640
FLIP, KEEP = Image.Transpose.FLIP_LEFT_RIGHT, Image.Resampling.BILINEAR


def download(root=Path("data")):
    folder = root / "construction-ppe"
    if not folder.exists():
        root.mkdir(exist_ok=True)
        archive = root / "ppe.zip"
        print("downloading Construction-PPE (648 MB)", flush=True)
        urllib.request.urlretrieve(URL, archive)
        zipfile.ZipFile(archive).extractall(root)
        archive.unlink()
    return folder


def splits(root, dev=100, seed=0):
    """The published validation images are kept as the test set; dev images come out of the training part."""
    train = sorted((root / "images/train").glob("*.jpg"))
    order = np.random.default_rng(seed).permutation(len(train))
    return {"train": [train[i] for i in order[dev:]], "dev": [train[i] for i in order[:dev]],
            "test": sorted((root / "images/val").glob("*.jpg"))}


def read_boxes(image_path):
    """(classes, normalised cx cy w h) from the label file that belongs to an image."""
    path = Path(str(image_path).replace("images", "labels")).with_suffix(".txt")
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    if not rows:
        return np.zeros(0, int), np.zeros((0, 4), np.float32)
    rows = np.array(rows, float)
    return rows[:, 0].astype(int), rows[:, 1:5].astype(np.float32)


def crop_boxes(boxes, classes, window, min_visible=0.4):
    """Express boxes relative to a crop (x0, y0, x1, y1 in 0..1); drop those that are mostly outside."""
    x0, y0, x1, y1 = window
    corners = np.concatenate([boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2], 1)
    cut = np.clip(corners, [x0, y0, x0, y0], [x1, y1, x1, y1])
    size = np.clip(cut[:, 2:] - cut[:, :2], 0, None)
    keep = size.prod(1) > min_visible * np.maximum(boxes[:, 2:].prod(1), 1e-9)
    scale = np.array([x1 - x0, y1 - y0], np.float32)
    centre = ((cut[:, :2] + cut[:, 2:]) / 2 - [x0, y0]) / scale
    return np.concatenate([centre, size / scale], 1)[keep].astype(np.float32), classes[keep]


class Images(torch.utils.data.Dataset):
    def __init__(self, paths, augment=False):
        self.paths, self.augment = paths, augment

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = ImageOps.exif_transpose(Image.open(self.paths[i])).convert("RGB")
        full = img.size
        classes, boxes = read_boxes(self.paths[i])
        if self.augment:
            u = torch.rand(6).tolist()
            if u[0] < 0.7:                                  # zoom in: many workers are tiny
                side = 0.5 + 0.5 * u[1]
                x0, y0 = u[2] * (1 - side), u[3] * (1 - side)
                window = (x0, y0, x0 + side, y0 + side)
                boxes, classes = crop_boxes(boxes, classes, window)
                img = img.crop([round(v * s) for v, s in zip(window, full * 2)])
            if u[4] < 0.5:
                img = img.transpose(FLIP)
                boxes[:, 0] = 1 - boxes[:, 0]
        x = np.asarray(img.resize((SIZE, SIZE), KEEP), np.float32) / 255
        if self.augment:
            x = np.clip((x - 0.5) * (0.8 + 0.4 * u[5]) + 0.5 + 0.2 * (torch.rand(1).item() - 0.5), 0, 1)
        return (torch.from_numpy(x.astype(np.float32)).permute(2, 0, 1),
                {"class_labels": torch.from_numpy(classes).long(), "boxes": torch.from_numpy(boxes)},
                torch.tensor(full[::-1]))


def collate(items):
    x, y, sizes = zip(*items)
    return torch.stack(x), list(y), torch.stack(sizes)
