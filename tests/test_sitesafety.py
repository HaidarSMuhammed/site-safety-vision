import numpy as np
import torch

from sitesafety.compliance import workers
from sitesafety.data import crop_boxes
from sitesafety.model import decode


def test_crop_keeps_visible_boxes_and_rescales():
    boxes = np.array([[0.25, 0.25, 0.1, 0.1], [0.9, 0.9, 0.1, 0.1]], np.float32)
    b, c = crop_boxes(boxes, np.array([3, 4]), (0, 0, 0.5, 0.5))
    assert c.tolist() == [3]
    np.testing.assert_allclose(b[0], [0.5, 0.5, 0.2, 0.2], atol=1e-6)


def test_gear_goes_to_the_worker_who_wears_it():
    boxes = np.array([[0, 0, 10, 30], [20, 0, 30, 30], [3, 0, 7, 4], [23, 0, 27, 4], [2, 8, 8, 18]], float)
    a, b = workers(boxes, np.ones(5), ["person", "person", "helmet", "no_helmet", "vest"])
    assert a.gear == {"helmet": True, "vest": True} and a.state == "ok"
    assert b.gear == {"helmet": False, "vest": None} and b.state == "missing"


def test_unseen_gear_is_not_reported_as_missing():
    assert workers(np.array([[0, 0, 9, 9.]]), np.ones(1), ["person"])[0].state == "unclear"


def test_a_carried_helmet_is_not_worn():
    boxes = np.array([[0, 0, 40, 100], [0, 55, 12, 65], [15, 0, 25, 10]], float)
    names = ["person", "helmet", "no_helmet"]
    assert workers(boxes, np.array([1, 0.9, 0.5]), names)[0].gear["helmet"] is False
    assert workers(boxes[:2], np.ones(2), names[:2])[0].gear["helmet"] is None
    assert workers(boxes[:2], np.ones(2), names[:2], head_share=1.0)[0].gear["helmet"] is True


def test_overlapping_workers_do_not_share_a_helmet():
    boxes = np.array([[0, 0, 40, 60], [10, 0, 20, 30], [12, 0, 18, 5]], float)
    big, small = workers(boxes, np.ones(3), ["person", "person", "helmet"])
    assert big.gear["helmet"] is None and small.gear["helmet"] is True


def test_decode_returns_pixel_corners():
    logits = torch.full((1, 2, 3), -9.0)
    logits[0, 1, 2] = 9.0
    boxes = torch.tensor([[[0.5, 0.5, 1, 1], [0.5, 0.25, 0.2, 0.5]]])
    r = decode(logits, boxes, torch.tensor([[100, 200]]), threshold=0.5, top=6)[0]
    assert r["labels"].tolist() == [2]
    np.testing.assert_allclose(r["boxes"][0], [80, 0, 120, 50], atol=1e-4)
