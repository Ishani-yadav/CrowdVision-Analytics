"""Module 4b - Structured event log (events.json + events.csv)."""
import csv
import json
import os


def fmt_ts(seconds):
    cs = int(round(seconds * 100))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    return f"{h:02d}:{m:02d}:{rem / 100:05.2f}"


class EventLogger:
    def __init__(self, include_event_type=True):
        self.events = []
        self.include_event_type = include_event_type

    def log(self, t, track_id, zone, action, dwell, event=None):
        rec = {
            "timestamp": fmt_ts(t),
            "track_id": int(track_id),
            "zone": zone if zone else "None",
            "action": action,
            "dwell_time_sec": round(float(dwell), 1),
        }
        if self.include_event_type and event:
            rec["event"] = event
        self.events.append(rec)

    def save(self, json_path, csv_path):
        for p in (json_path, csv_path):
            os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(self.events, f, indent=2)
        fields = ["timestamp", "track_id", "zone", "action", "dwell_time_sec"]
        if self.include_event_type:
            fields.append("event")
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(self.events)
