"""Click polygon corners on a video frame and print YAML for config.yaml. MOUSE ONLY.

    python tools/pick_zones.py --video input/crowd_video.mp4 --frame 300

LEFT-click  = add a corner (go around the area in order, 4-6 corners per zone)
RIGHT-click = finish the current zone (needs at least 3 corners)
RIGHT-click again with no corners in progress = finished, print the YAML
(Keyboard also works if the window has focus: u = undo, n = finish zone, s = done.)
"""
import argparse

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True)
ap.add_argument("--frame", type=int, default=0)
ap.add_argument("--max-height", type=int, default=900)
args = ap.parse_args()

cap = cv2.VideoCapture(args.video)
cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
ok, full = cap.read()
if not ok:
    raise SystemExit("Could not read frame")
H, W = full.shape[:2]
scale = min(1.0, args.max_height / H)
img = cv2.resize(full, (int(W * scale), int(H * scale)))
dh, dw = img.shape[:2]
zones, cur, state = [], [], {"done": False}
COLORS = [(0, 255, 255), (80, 80, 255), (0, 220, 0), (255, 160, 0)]


def redraw():
    canvas = img.copy()
    for i, pts in enumerate(zones + [cur]):
        col = COLORS[i % 4]
        for p in pts:
            cv2.circle(canvas, p, 5, col, -1)
        for a, b in zip(pts, pts[1:]):
            cv2.line(canvas, a, b, col, 2)
        if pts is not cur and len(pts) > 2:
            cv2.line(canvas, pts[-1], pts[0], col, 2)
            cv2.putText(canvas, f"Zone {chr(65 + i)}", (pts[0][0] + 6, pts[0][1] + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    msg = f"zones: {len(zones)} | corners in current: {len(cur)} | RIGHT-click = finish zone / finish all"
    cv2.putText(canvas, msg, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.imshow("pick zones", canvas)


def finish_zone():
    if len(cur) >= 3:
        zones.append(cur.copy())
        cur.clear()


def on_mouse(ev, x, y, *_):
    if ev == cv2.EVENT_LBUTTONDOWN:
        cur.append((x, y))
    elif ev == cv2.EVENT_RBUTTONDOWN:
        if len(cur) >= 3:
            finish_zone()
        elif not cur:
            state["done"] = True
    redraw()


cv2.namedWindow("pick zones")
cv2.setMouseCallback("pick zones", on_mouse)
redraw()
while not state["done"]:
    k = cv2.waitKey(50) & 0xFF
    if k == ord("n"):
        finish_zone(); redraw()
    elif k == ord("u") and cur:
        cur.pop(); redraw()
    elif k in (ord("s"), ord("q")):
        finish_zone(); break
cv2.destroyAllWindows()

if len(zones) < 2:
    print(f"\nOnly {len(zones)} zone(s) drawn - the assignment needs at least 2.")
print("\nPaste under `polygons:` in config.yaml (replace the old zones)\n")
for i, pts in enumerate(zones):
    norm = [[round(x / dw, 3), round(y / dh, 3)] for x, y in pts]
    print(f'    - name: "Zone {chr(65 + i)}"\n      color: {list(COLORS[i % 4])}\n      points: {norm}')
