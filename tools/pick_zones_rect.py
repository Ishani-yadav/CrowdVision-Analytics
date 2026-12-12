"""Draw zones by DRAGGING rectangles on a video frame (no polygon clicking, no 'n' key).

    python tools/pick_zones_rect.py --video input/crowd_video.mp4 --frame 300

For each zone: drag a box with the mouse, press ENTER (or SPACE) to confirm it.
When you have drawn all zones (at least 2), press ESC to finish.
The YAML is printed in the terminal; paste it under `polygons:` in config.yaml.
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
    raise SystemExit("Could not read that frame number (is it beyond the video length?)")
H, W = full.shape[:2]
scale = min(1.0, args.max_height / H)
img = cv2.resize(full, (int(W * scale), int(H * scale)))
dh, dw = img.shape[:2]

rects = []
title = "Drag a zone, ENTER = confirm, ESC = finished"
while True:
    x, y, w, h = cv2.selectROI(title, img, showCrosshair=False)
    if w < 10 or h < 10:          # ESC / cancel / tiny box => finished
        break
    rects.append((x, y, w, h))
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 255), 2)
    cv2.putText(img, f"Zone {chr(64 + len(rects))}", (x + 6, y + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
cv2.destroyAllWindows()

if len(rects) < 2:
    print(f"\nOnly {len(rects)} zone(s) drawn - the assignment needs at least 2. Run it again.")
print("\nPaste under `polygons:` in config.yaml (replace the old zones)\n")
colors = [[0, 200, 255], [80, 80, 255], [0, 220, 0], [255, 160, 0]]
for i, (x, y, w, h) in enumerate(rects):
    x1, y1, x2, y2 = (round(v, 3) for v in (x / dw, y / dh, (x + w) / dw, (y + h) / dh))
    print(f'    - name: "Zone {chr(65 + i)}"\n      color: {colors[i % 4]}\n'
          f'      points: [[{x1}, {y1}], [{x2}, {y1}], [{x2}, {y2}], [{x1}, {y2}]]')
