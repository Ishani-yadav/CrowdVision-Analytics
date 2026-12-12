"""Remove short-lived fragment IDs from the event log (post-processing, originals untouched).

    python tools/clean_events.py                 # drops IDs that lived < 1.0 s
    python tools/clean_events.py --min-seconds 2

Reads  output/tracks_summary.json, events.json, events.csv, dwell_summary.json
Writes output/events_clean.json, events_clean.csv, dwell_summary_clean.json
An ID that is still alive at the very end of the video is KEPT (the clip just ended).
"""
import argparse
import csv
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="output")
ap.add_argument("--min-seconds", type=float, default=1.0)
args = ap.parse_args()
p = lambda n: os.path.join(args.dir, n)

tracks = json.load(open(p("tracks_summary.json")))
video_end = max(v["last_sec"] for v in tracks.values())
drop = {int(k) for k, v in tracks.items()
        if v["seconds"] < args.min_seconds and v["last_sec"] < video_end - 0.3}
print(f"Dropping {len(drop)} fragment IDs (lived < {args.min_seconds}s): {sorted(drop)}")

events = json.load(open(p("events.json")))
kept = [e for e in events if e["track_id"] not in drop]
json.dump(kept, open(p("events_clean.json"), "w"), indent=2)
if kept:
    with open(p("events_clean.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(kept[0].keys()))
        w.writeheader()
        w.writerows(kept)

dwell = json.load(open(p("dwell_summary.json")))
json.dump({k: v for k, v in dwell.items() if int(k) not in drop},
          open(p("dwell_summary_clean.json"), "w"), indent=2)
print(f"Events: {len(events)} -> {len(kept)}   |   people in dwell summary: {len(dwell)} -> {len(dwell) - len([k for k in dwell if int(k) in drop])}")
