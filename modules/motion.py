"""Motion history, speed estimation, loitering and trajectory trails."""

from collections import defaultdict, deque

import numpy as np


class MotionTracker:
    def __init__(
        self,
        trail_len=40,
        smooth_window=5,
        loiter_seconds=5.0,
        loiter_radius_bh=0.8,
        speed_window=0.5,
        stale_seconds=5.0,
        max_observation_gap=1.0,
        max_jump_bh=0.8,
        depth_gain=2.0,
        loiter_max_scale_change=0.35,
    ):
        self.trails = defaultdict(lambda: deque(maxlen=trail_len))
        self.hist = defaultdict(deque)
        self.last_seen = {}

        self.smooth_window = max(1, int(smooth_window))
        self.loiter_seconds = float(loiter_seconds)
        self.loiter_radius_bh = float(loiter_radius_bh)
        self.speed_window = float(speed_window)
        self.stale_seconds = float(stale_seconds)
        self.max_observation_gap = float(max_observation_gap)
        self.max_jump_bh = float(max_jump_bh)
        self.depth_gain = float(depth_gain)
        self.loiter_max_scale_change = float(loiter_max_scale_change)

    def update(self, tid, t, det):
        t = float(t)

        center = np.asarray(det.center, dtype=np.float64)
        height = float(det.height)

        if (
            not np.all(np.isfinite(center))
            or not np.isfinite(height)
            or height <= 1
        ):
            return

        history = self.hist[tid]

        if history:
            pt, px, py, ph = history[-1]

            jump = float(
                np.hypot(center[0] - px, center[1] - py)
            )

            if (
                t - pt > self.max_observation_gap
                or jump > self.max_jump_bh * max(height, ph)
            ):
                history.clear()
                self.trails[tid].clear()

        self.last_seen[tid] = t
        self.trails[tid].append(center)

        history.append(
            (t, float(center[0]), float(center[1]), height)
        )

        while history and t - history[0][0] > self.loiter_seconds:
            history.popleft()

    @staticmethod
    def _smooth_height(items):
        if not items:
            return 0.0

        return float(np.median([item[3] for item in items]))

    def speed_bh(self, tid):
        """Estimate speed in body-heights per second."""

        history = self.hist.get(tid)

        if history is None or len(history) < 2:
            return 0.0

        items = list(history)
        now = items[-1]
        start_idx = 0

        for i in range(len(items) - 1, -1, -1):
            if now[0] - items[i][0] >= self.speed_window:
                start_idx = i
                break

        start = items[start_idx]
        dt = now[0] - start[0]

        if (
            dt <= 0
            or dt < self.speed_window * 0.5
            or dt > self.max_observation_gap
        ):
            return 0.0

        h_now = self._smooth_height(items[-3:])

        h_start = self._smooth_height(
            items[max(0, start_idx - 1):start_idx + 2]
        )

        med_h = max(
           float(np.median([item[3] for item in items[start_idx:]])),
            1.0,
        )

        lateral = (
            np.hypot(
                now[1] - start[1],
                now[2] - start[2],
            )
            / med_h
            / dt
        )

        depth = (
            abs(
                np.log(
                    max(h_now, 1.0) / max(h_start, 1.0)
                )
            )
            / dt
        )

        return float(lateral + self.depth_gain * depth)

    def is_loitering(self, tid):
        """Check whether a person remains in a small, stable area."""

        history = self.hist.get(tid)

        if history is None or len(history) < 2:
            return False

        if (
            history[-1][0] - history[0][0]
            < 0.9 * self.loiter_seconds
        ):
            return False

        times = [item[0] for item in history]

        if any(
            times[i] - times[i - 1] > self.max_observation_gap
            for i in range(1, len(times))
        ):
            return False

        points = np.asarray(
            [[item[1], item[2]] for item in history],
            dtype=np.float64,
        )

        heights = np.asarray(
            [item[3] for item in history],
            dtype=np.float64,
        )

        med_h = float(np.median(heights))

        max_distance = np.linalg.norm(
            points - points.mean(axis=0),
            axis=1,
        ).max()

        scale_change = (
            heights.max() - heights.min()
        ) / max(med_h, 1.0)

        return bool(
            max_distance < self.loiter_radius_bh * med_h
            and scale_change < self.loiter_max_scale_change
        )

    def smooth_trail(self, tid):
        """Return a smoothed trajectory as integer pixel coordinates."""

        points = list(self.trails.get(tid, []))

        if not points:
            return np.empty((0, 2), dtype=np.int32)

        array = np.asarray(points, dtype=np.float64)
        array = array[np.all(np.isfinite(array), axis=1)]

        if len(array) == 0:
            return np.empty((0, 2), dtype=np.int32)

        if len(array) == 1:
            return np.rint(array).astype(np.int32)

        output = []

        for i in range(len(array)):
            window = array[
                max(0, i - self.smooth_window + 1):i + 1
            ]
            output.append(window.mean(axis=0))

        return np.rint(output).astype(np.int32)

    def expire(self, t):
        """Remove stale motion histories."""

        t = float(t)

        expired = [
            tid
            for tid, last_seen in self.last_seen.items()
            if t - last_seen > self.stale_seconds
        ]

        for tid in expired:
            self.last_seen.pop(tid, None)
            self.hist.pop(tid, None)
            self.trails.pop(tid, None)

        return expired