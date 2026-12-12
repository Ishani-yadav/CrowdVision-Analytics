
"""Virtual polygon zones, entry/exit events and cumulative dwell time."""

from collections import defaultdict

import cv2
import numpy as np


class ZoneAnalytics:
    def __init__(self, zones_cfg, frame_w, frame_h):
        self.min_frames = max(
            1, int(zones_cfg.get("min_frames_to_switch", 3))
        )
        self.lost_timeout = float(
            zones_cfg.get("lost_timeout_sec", 1.5)
        )

        # Do not count long gaps between observations as continuous dwell.
        self.max_dwell_gap = float(
            zones_cfg.get("max_dwell_gap_sec", 0.5)
        )

        normalized = (
            zones_cfg.get("coordinates", "normalized") == "normalized"
        )

        self.zones = []

        for zone in zones_cfg["polygons"]:
            points = np.asarray(zone["points"], dtype=np.float32)

            if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
                raise ValueError(
                    f"Invalid polygon points for zone: {zone.get('name')}"
                )

            if normalized:
                points[:, 0] *= frame_w
                points[:, 1] *= frame_h

            self.zones.append({
                "name": zone["name"],
                "poly": points,
                "color": tuple(
                    int(c) for c in zone.get("color", (0, 255, 0))
                ),
            })

        self.current = {}
        self.pending = {}
        self.dwell = defaultdict(lambda: defaultdict(float))
        self.last_t = {}
        self.last_seen = {}

    def locate(self, point):
        """Return the first polygon containing the supplied foot point."""
        x, y = float(point[0]), float(point[1])

        for zone in self.zones:
            polygon = zone["poly"].reshape(-1, 1, 2)

            if cv2.pointPolygonTest(
                polygon, (x, y), False
            ) >= 0:
                return zone["name"]

        return None

    def _ev(self, kind, tid, zone):
        return {
            "event": kind,
            "track_id": tid,
            "zone": zone,
            "dwell": self.dwell[tid][zone],
        }

    def update(self, tid, foot, t):
        """
        Update one person's zone state.

        Returns entry/exit events. Call once per observed person per frame.
        """
        t = float(t)
        events = []

        previous_seen = self.last_seen.get(tid)
        self.last_seen[tid] = t

        previous_t = self.last_t.get(tid)
        current_zone = self.current.get(tid)

        # Count dwell only when observations are close enough together.
        if current_zone is not None and previous_t is not None:
            dt = t - previous_t

            if 0 < dt <= self.max_dwell_gap:
                self.dwell[tid][current_zone] += dt

        self.last_t[tid] = t

        observed_zone = self.locate(foot)

        if observed_zone == current_zone:
            self.pending.pop(tid, None)
            return events

        previous_candidate, count = self.pending.get(tid, (None, 0))

        if previous_candidate == observed_zone:
            count += 1
        else:
            count = 1

        self.pending[tid] = (observed_zone, count)

        if count >= self.min_frames:
            if current_zone is not None:
                events.append(
                    self._ev("zone_exit", tid, current_zone)
                )

            if observed_zone is not None:
                events.append(
                    self._ev("zone_enter", tid, observed_zone)
                )

            self.current[tid] = observed_zone
            self.pending.pop(tid, None)

        return events

    def expire(self, t):
        """Close visits when a track has not been observed recently."""
        t = float(t)
        events = []

        expired = [
            tid
            for tid, last_seen in self.last_seen.items()
            if t - last_seen > self.lost_timeout
        ]

        for tid in expired:
            zone = self.current.get(tid)

            if zone is not None:
                events.append(
                    self._ev("zone_exit", tid, zone)
                )

            # Preserve cumulative dwell history for the final summary.
            self.current.pop(tid, None)
            self.pending.pop(tid, None)
            self.last_t.pop(tid, None)
            self.last_seen.pop(tid, None)

        return events

    def flush(self):
        """Close all remaining zone visits at the end of the video."""
        events = []

        for tid, zone in list(self.current.items()):
            if zone is not None:
                events.append(
                    self._ev("zone_exit", tid, zone)
                )

        self.current.clear()
        self.pending.clear()
        self.last_t.clear()
        self.last_seen.clear()

        return events

    def current_zone(self, tid):
        return self.current.get(tid)

    def dwell_in(self, tid, zone):
        if zone is None:
            return 0.0

        return self.dwell[tid][zone]

    def people_per_zone(self):
        counts = {
            zone["name"]: 0
            for zone in self.zones
        }

        for zone in self.current.values():
            if zone is not None:
                counts[zone] += 1

        return counts

    def summary(self):
        return {
            str(tid): {
                zone: round(seconds, 2)
                for zone, seconds in zone_times.items()
                if seconds > 0
            }
            for tid, zone_times in self.dwell.items()
            if any(seconds > 0 for seconds in zone_times.values())
        }
