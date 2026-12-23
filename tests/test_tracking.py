import numpy as np

from sitesafety.compliance import Worker
from sitesafety.tracking import Tracker


def person(x, score=0.9, helmet=True, vest=True):
    return Worker(np.array([x, 0, x + 20, 60.0]), score, {"helmet": helmet, "vest": vest})


def test_two_walking_workers_keep_their_numbers():
    tracker = Tracker()
    for n in range(20):
        tracks = tracker.step([person(200 - 2 * n), person(2 * n)])
    assert {t.number: round(t.box[0]) for t in tracks} == {1: 162, 2: 38}


def test_a_short_gap_does_not_create_a_new_worker():
    tracker = Tracker()
    for n in range(30):
        tracks = tracker.step([] if 12 <= n < 18 else [person(2 * n)])
    assert [t.number for t in tracks] == [1] and tracker.count == 1


def test_weak_detections_continue_tracks_but_do_not_start_them():
    tracker = Tracker()
    for _ in range(10):
        assert tracker.step([person(0, score=0.4)]) == []
    for _ in range(6):
        tracker.step([person(0)])
    assert len(tracker.step([person(0, score=0.4)])) == 1 and tracker.count == 1


def test_voting_ignores_single_wrong_frames():
    tracker = Tracker()
    for n in range(20):
        tracks = tracker.step([person(0, helmet=n % 7 != 3, vest=None)])
    assert tracks[0].gear() == {"helmet": True, "vest": None}
