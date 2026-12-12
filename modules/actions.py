"""Rule-based action recognition from COCO pose keypoints and motion."""

from collections import Counter, defaultdict, deque

import numpy as np


L_SH, R_SH = 5, 6
L_EL, R_EL = 7, 8
L_WR, R_WR = 9, 10
L_HIP, R_HIP = 11, 12
L_KN, R_KN = 13, 14


class ActionRecognizer:
    def __init__(self, cfg):
        self.kp_conf = float(cfg.get("kp_conf", 0.4))
        self.min_h = float(cfg.get("min_box_height_px", 50))
        self.walk_thr = float(cfg.get("walk_speed_bh_per_sec", 0.25))
        self.walk_exit = 0.6 * self.walk_thr
        self.sit_ratio = float(cfg.get("sitting_ratio", 0.35))
        self.hand_margin = float(cfg.get("hand_raise_margin", 0.10))

        self.enable_sitting = cfg.get("enable_sitting", True)
        self.enable_reaching = cfg.get("enable_reaching", True)

        self.min_hold = max(1, int(cfg.get("min_hold_frames", 10)))
        self.warmup = max(1, int(cfg.get("warmup_frames", 8)))

        window = max(1, int(cfg.get("smooth_window", 20)))
        self.votes = defaultdict(lambda: deque(maxlen=window))

        self.moving = {}
        self.stable = {}
        self.cand = {}

    def _ok(self, kc, *indices):
        return all(
            i < len(kc) and kc[i] >= self.kp_conf
            for i in indices
        )

    def _valid_pose(self, det):
        kp = np.asarray(det.kps)
        kc = np.asarray(det.kconf)

        return (
            kp.shape == (17, 2)
            and kc.shape == (17,)
            and np.all(np.isfinite(kp))
            and np.all(np.isfinite(kc))
        )

    def raw(self, det, speed_bh, loitering):
        """Classify one observation before temporal smoothing."""
        h = float(det.height)

        if self._valid_pose(det) and h >= self.min_h:
            kp = np.asarray(det.kps)
            kc = np.asarray(det.kconf)

            # Hand raised: wrist is clearly above shoulder.
            for wrist, shoulder in (
                (L_WR, L_SH),
                (R_WR, R_SH),
            ):
                if self._ok(kc, wrist, shoulder):
                    wrist_y = kp[wrist][1]
                    shoulder_y = kp[shoulder][1]

                    if wrist_y < shoulder_y - self.hand_margin * h:
                        return "Hand Raised / Reaching"

            # Reaching: wrist and shoulder are at similar heights,
            # with a plausible extended arm.
            if self.enable_reaching:
                for wrist, elbow, shoulder in (
                    (L_WR, L_EL, L_SH),
                    (R_WR, R_EL, R_SH),
                ):
                    if self._ok(kc, wrist, elbow, shoulder):
                        wrist_point = kp[wrist]
                        elbow_point = kp[elbow]
                        shoulder_point = kp[shoulder]

                        dx = abs(wrist_point[0] - shoulder_point[0])
                        dy = abs(wrist_point[1] - shoulder_point[1])

                        arm_length = np.linalg.norm(
                            wrist_point - elbow_point
                        ) + np.linalg.norm(
                            elbow_point - shoulder_point
                        )

                        if (
                            dx > 0.45 * h
                            and dy < 0.18 * h
                            and arm_length < 1.2 * h
                        ):
                            return "Hand Raised / Reaching"

            # Sitting: use shoulder, hip and knee geometry.
            if self.enable_sitting and self._ok(
                kc, L_SH, R_SH, L_HIP, R_HIP, L_KN, R_KN
            ):
                shoulder = (kp[L_SH] + kp[R_SH]) / 2
                hip = (kp[L_HIP] + kp[R_HIP]) / 2
                knee = (kp[L_KN] + kp[R_KN]) / 2

                torso = hip[1] - shoulder[1]

                if torso > 5:
                    knee_hip_ratio = abs(knee[1] - hip[1]) / torso

                    if knee_hip_ratio < self.sit_ratio:
                        return "Sitting"

        # Walking is determined using actual measured speed.
        was_moving = self.moving.get(det.track_id, False)
        threshold = self.walk_exit if was_moving else self.walk_thr

        if speed_bh > threshold:
            return "Walking"

        return "Loitering" if loitering else "Standing"

    def update(self, tid, det, speed_bh, loitering):
        """Apply walking hysteresis, majority voting and hold duration."""
        was_moving = self.moving.get(tid, False)

        moving = (
            speed_bh > self.walk_exit
            if was_moving
            else speed_bh > self.walk_thr
        )

        self.moving[tid] = moving

        # Pass the actual speed instead of a synthetic fixed value.
        label = self.raw(det, speed_bh, loitering)

        votes = self.votes[tid]
        votes.append(label)

        # Majority vote; ties are resolved by the most recent label.
        counts = Counter(votes)
        latest = {
            item: index
            for index, item in enumerate(votes)
        }

        smoothed = max(
            counts,
            key=lambda item: (counts[item], latest[item])
        )

        if tid not in self.stable:
            if len(votes) < self.warmup:
                return "Unknown"

            self.stable[tid] = smoothed

        elif smoothed != self.stable[tid]:
            candidate, count = self.cand.get(tid, (None, 0))

            count = count + 1 if candidate == smoothed else 1
            self.cand[tid] = (smoothed, count)

            if count >= self.min_hold:
                self.stable[tid] = smoothed
                self.cand.pop(tid, None)

        else:
            self.cand.pop(tid, None)

        return self.stable[tid]

    def current(self, tid):
        return self.stable.get(tid, "Unknown")

    def forget(self, tid):
        for state in (
            self.votes,
            self.moving,
            self.stable,
            self.cand,
        ):
            state.pop(tid, None)
