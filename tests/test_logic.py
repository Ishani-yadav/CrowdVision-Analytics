"""Quick tests of zone / action / motion logic (no model or video needed).
Run:  python tests/test_logic.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from modules.actions import ActionRecognizer
from modules.tracker import Detection
from modules.logger import fmt_ts
from modules.motion import MotionTracker
from modules.zones import ZoneAnalytics


def make_det(tid=1, x=100, wrist_y=230, knee_y=260, box=(100, 100, 160, 300)):
    kp = np.zeros((17, 2)); kc = np.ones(17)
    kp[5], kp[6] = (110, 150), (150, 150)
    kp[9], kp[10] = (105, wrist_y), (155, wrist_y)
    kp[11], kp[12] = (115, 220), (145, 220)
    kp[13], kp[14] = (115, knee_y), (145, knee_y)
    return Detection(tid, np.array(box, float), 0.9, kp, kc)


def test_fmt_ts():
    assert fmt_ts(74.5) == "00:01:14.50"
    assert fmt_ts(59.999) == "00:01:00.00"


def test_zones():
    cfg = {"coordinates": "pixels", "min_frames_to_switch": 2, "polygons": [
        {"name": "A", "points": [[0, 0], [100, 0], [100, 100], [0, 100]]},
        {"name": "B", "points": [[200, 0], [300, 0], [300, 100], [200, 100]]}]}
    z = ZoneAnalytics(cfg, 400, 200)
    evs, t = [], 0.0
    for _ in range(30):                       # 30 frames @ 10 FPS inside A
        evs += z.update(1, (50, 50), t); t += 0.1
    assert [e["event"] for e in evs] == ["zone_enter"] and evs[0]["zone"] == "A"
    assert abs(z.dwell_in(1, "A") - 2.8) < 0.2
    evs = []
    for _ in range(5):                        # jump to B
        evs += z.update(1, (250, 50), t); t += 0.1
    assert [e["event"] for e in evs] == ["zone_exit", "zone_enter"]
    assert evs[0]["zone"] == "A" and evs[0]["dwell"] > 2.5


def test_actions():
    rec = ActionRecognizer({"smooth_window": 1})
    assert rec.raw(make_det(), 0.0, False) == "Standing"
    assert rec.raw(make_det(), 1.0, False) == "Walking"
    assert rec.raw(make_det(), 0.0, True) == "Loitering"
    assert rec.raw(make_det(wrist_y=100), 0.0, False) == "Hand Raised / Reaching"
    assert rec.raw(make_det(knee_y=230), 0.0, False) == "Sitting"


def test_loitering():
    m = MotionTracker(loiter_seconds=5, loiter_radius_bh=0.8)
    for i in range(80):                       # 8 s almost stationary
        m.update(1, i * 0.1, make_det())
    assert m.is_loitering(1)
    m2 = MotionTracker(loiter_seconds=5)
    for i in range(80):                       # walking 20 px per frame
        m2.update(2, i * 0.1, make_det(box=(100 + 20 * i, 100, 160 + 20 * i, 300)))
    assert not m2.is_loitering(2) and m2.speed_bh(2) > 0.25


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
