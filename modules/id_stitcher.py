"""Appearance and motion based stable ID stitching for pedestrian tracking."""

from collections import defaultdict

import cv2
import numpy as np


class IDStitcher:
    def __init__(
        self,
        min_hits=5,
        max_gap=4.0,
        base_radius_bh=0.6,
        speed_bh=0.8,
        max_appearance=0.55,
        size_ratio=(0.6, 1.7),
        ambiguity_margin=0.12,
    ):
        self.min_hits = max(1, int(min_hits))
        self.max_gap = float(max_gap)
        self.base_radius_bh = float(base_radius_bh)
        self.speed_bh = float(speed_bh)
        self.max_appearance = float(max_appearance)
        self.max_app = self.max_appearance
        self.size_ratio = tuple(size_ratio)
        self.ambiguity_margin = float(ambiguity_margin)

        self.raw2sid = {}
        self.raw_seen = set()
        self.hits = defaultdict(int)
        self.state = {}
        self.next_sid = 1

    def _appearance(self, frame, box):
        """Extract a normalized HSV histogram from the pedestrian crop."""
        if frame is None or frame.size == 0:
            return None

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = map(int, box)

        x1 = max(0, min(w - 1, x1))
        x2 = max(x1 + 1, min(w, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(y1 + 1, min(h, y2))

        # Use the central upper-body region to reduce background influence.
        crop = frame[
            y1 + int((y2 - y1) * 0.10):
            y1 + int((y2 - y1) * 0.75),
            x1:x2
        ]

        if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
            return None

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist(
            [hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]
        )
        cv2.normalize(hist, hist, alpha=1, norm_type=cv2.NORM_L1)
        return hist

    @staticmethod
    def _center(box):
        return np.array(
            [(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0],
            dtype=np.float64,
        )

    @staticmethod
    def _height(box):
        return max(1.0, float(box[3] - box[1]))

    def _candidate_score(self, sid, t, box, feature):
        """Return a match score, or None when the match is not reliable."""
        previous = self.state.get(sid)
        if previous is None:
            return None

        gap = float(t) - previous["t"]
        if gap <= 0 or gap > self.max_gap:
            return None

        old_box = previous["box"]
        old_height = self._height(old_box)
        new_height = self._height(box)

        ratio = new_height / old_height
        if not (self.size_ratio[0] <= ratio <= self.size_ratio[1]):
            return None

        center = self._center(box)
        predicted = previous["center"] + previous["vel"] * gap

        distance_bh = np.linalg.norm(center - predicted) / old_height
        allowed_distance = self.base_radius_bh + self.speed_bh * gap

        # Prevent excessively large search regions after long gaps.
        allowed_distance = min(allowed_distance, 3.5)

        if distance_bh > allowed_distance:
            return None

        old_feature = previous["feature"]
        if feature is None or old_feature is None:
            return None

        appearance_distance = float(
            cv2.compareHist(
                old_feature.astype(np.float32),
                feature.astype(np.float32),
                cv2.HISTCMP_BHATTACHARYYA,
            )
        )

        if appearance_distance > self.max_appearance:
            return None

        motion_score = distance_bh / max(allowed_distance, 1e-6)
        appearance_score = appearance_distance / max(self.max_appearance, 1e-6)
        size_score = abs(np.log(ratio)) / max(
            abs(np.log(self.size_ratio[0])),
            abs(np.log(self.size_ratio[1])),
            1e-6,
        )

        return (
            0.45 * motion_score
            + 0.40 * appearance_score
            + 0.15 * size_score
        )

    def update(self, t, frame, dets):
        """
        Input:
            dets = [(raw_id, box, confidence, *extra)]

        Output:
            [(stable_id, box, confidence, *extra)]
        """
        confirmed = []
        active_sids = set()

        # First retain all already-established raw-ID mappings.
        for rid, box, conf, *extra in dets:
            rid = int(rid)
            if rid < 0:
                continue

            self.raw_seen.add(rid)

            self.hits[rid] += 1
            if self.hits[rid] < self.min_hits:
                continue

            confirmed.append((rid, box, conf, extra))

            if rid in self.raw2sid:
                active_sids.add(self.raw2sid[rid])

        # Collect newly confirmed raw IDs that need a stable identity.
        new_tracks = [
            item for item in confirmed
            if item[0] not in self.raw2sid
        ]

        features = {
            rid: self._appearance(frame, box)
            for rid, box, conf, extra in new_tracks
        }

        # Generate candidate matches against recently lost identities.
        candidates_by_rid = {}

        for rid, box, conf, extra in new_tracks:
            candidates = []

            for sid in self.state:
                if sid in active_sids:
                    continue

                score = self._candidate_score(
                    sid, t, box, features[rid]
                )

                if score is not None:
                    candidates.append((score, sid))

            candidates.sort(key=lambda item: item[0])
            candidates_by_rid[rid] = candidates

        # Reject ambiguous matches, then assign the remaining matches
        # in ascending score order so one identity cannot be reused twice.
        proposed = []

        for rid, candidates in candidates_by_rid.items():
            if not candidates:
                continue

            best_score, best_sid = candidates[0]

            if len(candidates) > 1:
                second_score = candidates[1][0]
                if second_score - best_score < self.ambiguity_margin:
                    continue

            proposed.append((best_score, rid, best_sid))

        proposed.sort()
        assigned_rids = set()

        for score, rid, sid in proposed:
            if rid in assigned_rids or sid in active_sids:
                continue

            self.raw2sid[rid] = sid
            active_sids.add(sid)
            assigned_rids.add(rid)

        # Allocate new stable IDs to tracks without a safe match.
        for rid, box, conf, extra in new_tracks:
            if rid not in self.raw2sid:
                self.raw2sid[rid] = self.next_sid
                self.next_sid += 1

        # Update state and produce the output detections.
        output = []
        seen_sids = set()

        for rid, box, conf, extra in confirmed:
            sid = self.raw2sid[rid]

            if sid in seen_sids:
                continue

            feature = self._appearance(frame, box)
            self._update(sid, t, box, feature)

            seen_sids.add(sid)
            output.append((sid, box, conf, *extra))

        self._expire(t)
        return output

    def _update(self, sid, t, box, feature):
        box = np.asarray(box, dtype=np.float64)
        center = self._center(box)
        previous = self.state.get(sid)

        if previous is None:
            velocity = np.zeros(2, dtype=np.float64)
            updated_feature = feature
        else:
            dt = float(t) - previous["t"]

            if dt > 0:
                measured_velocity = (
                    center - previous["center"]
                ) / dt
                velocity = (
                    0.65 * previous["vel"]
                    + 0.35 * measured_velocity
                )
            else:
                velocity = previous["vel"]

            old_feature = previous["feature"]

            if feature is None:
                updated_feature = old_feature
            elif old_feature is None:
                updated_feature = feature
            else:
                updated_feature = (
                    0.80 * old_feature + 0.20 * feature
                )
                cv2.normalize(
                    updated_feature,
                    updated_feature,
                    alpha=1,
                    norm_type=cv2.NORM_L1,
                )

        self.state[sid] = {
            "t": float(t),
            "box": box.copy(),
            "center": center.copy(),
            "vel": velocity.copy(),
            "feature": (
                updated_feature.copy()
                if updated_feature is not None
                else None
            ),
        }

    def _expire(self, t):
        expired = [
            sid for sid, state in self.state.items()
            if float(t) - state["t"] > self.max_gap * 3
        ]

        for sid in expired:
            del self.state[sid]

    @property
    def n_stable(self):
        return self.next_sid - 1
