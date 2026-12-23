"""RT-DETRv2 (ResNet-18) pretrained on COCO, with a new head for the safety classes."""
import torch
from transformers import RTDetrV2ForObjectDetection

from .data import NAMES

BASE = "PekingU/rtdetr_v2_r18vd"


def build(source=BASE):
    return RTDetrV2ForObjectDetection.from_pretrained(
        source, id2label=dict(enumerate(NAMES)), label2id={n: i for i, n in enumerate(NAMES)},
        ignore_mismatched_sizes=True)


def decode(logits, boxes, sizes, threshold=0.0, top=300):
    """Scores, labels and pixel boxes per image. The head is one sigmoid per class, so there is no NMS."""
    scores, flat = logits.sigmoid().flatten(1).topk(top)
    query, label = flat // logits.shape[-1], flat % logits.shape[-1]
    b = boxes.gather(1, query[..., None].expand(-1, -1, 4))
    corners = torch.cat([b[..., :2] - b[..., 2:] / 2, b[..., :2] + b[..., 2:] / 2], -1)
    corners = corners * sizes.flip(1).repeat(1, 2)[:, None].to(corners)
    return [{"scores": s[s > threshold], "labels": l[s > threshold], "boxes": c[s > threshold]}
            for s, l, c in zip(scores, label, corners)]
