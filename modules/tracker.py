
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Detection:
    track_id: int
    box: np.ndarray
    conf: float
    kps: np.ndarray
    kconf: np.ndarray

    @property
    def foot(self):
        return (
            float((self.box[0] + self.box[2]) / 2),
            float(self.box[3])
        )

    @property
    def center(self):
        return (
            float((self.box[0] + self.box[2]) / 2),
            float((self.box[1] + self.box[3]) / 2)
        )

    @property
    def height(self):
        return float(max(0, self.box[3] - self.box[1]))

    @property
    def width(self):
        return float(max(0, self.box[2] - self.box[0]))


class PersonTracker:
    """
    YOLO Pose + ByteTrack.

    Supports optional cropping and enlargement for small pedestrians.
    All returned boxes and keypoints use original-frame coordinates.
    """

    def __init__(self, cfg, device="cpu"):
        from ultralytics import YOLO

        self.model = YOLO(cfg["weights"])

        self.kwargs = {
            "persist": True,
            "tracker": cfg["tracker"],
            "classes": [0],
            "conf": float(cfg.get("conf", 0.15)),
            "iou": float(cfg.get("iou", 0.5)),
            "imgsz": int(cfg.get("imgsz", 1280)),
            "device": device,
            "verbose": False,
            "max_det": int(cfg.get("max_det", 300)),
        }

        self.filter_boxes = cfg.get("filter_boxes", True)
        self.min_h_frac = float(cfg.get("min_h_frac", 0.01))
        self.max_h_frac = float(cfg.get("max_h_frac", 0.70))
        self.min_aspect = float(cfg.get("min_aspect", 0.20))
        self.max_aspect = float(cfg.get("max_aspect", 5.5))

        self.ignore_regions = cfg.get("ignore_regions", [])
        self.inference_crop = cfg.get("inference_crop", None)

        self.debug = bool(cfg.get("debug", False))
        self.frame_count = 0

        print(f"YOLO model loaded on {device}")
        print(f"Tracker configuration: {cfg['tracker']}")
        print(f"Detection confidence: {self.kwargs['conf']}")
        print(f"Ignore regions configured: {len(self.ignore_regions)}")
        print(f"Inference crop: {self.inference_crop}")

    def _apply_ignore_regions(self, frame):
        masked = frame.copy()
        height, width = masked.shape[:2]

        for region in self.ignore_regions:
            points = region.get("points", [])

            if len(points) < 3:
                continue

            polygon = np.array(
                [
                    [
                        int(round(float(x) * width)),
                        int(round(float(y) * height))
                    ]
                    for x, y in points
                ],
                dtype=np.int32
            )

            cv2.fillPoly(masked, [polygon], (114, 114, 114))

        return masked

    def _prepare_inference_frame(self, frame):
        height, width = frame.shape[:2]

        if self.inference_crop is None:
            return frame, 0, 0, 1.0, 1.0

        top_ratio, bottom_ratio = self.inference_crop

        top = max(0, min(height - 1, int(height * top_ratio)))
        bottom = max(top + 1, min(height, int(height * bottom_ratio)))

        cropped = frame[top:bottom, :]

        target_size = self.kwargs["imgsz"]

        enlarged = cv2.resize(
            cropped,
            (target_size, target_size),
            interpolation=cv2.INTER_CUBIC
        )

        scale_x = cropped.shape[1] / target_size
        scale_y = cropped.shape[0] / target_size

        return enlarged, 0, top, scale_x, scale_y

    def _valid_box(self, box, frame_height):
        x1, y1, x2, y2 = box

        width = float(x2 - x1)
        height = float(y2 - y1)

        if width <= 1 or height <= 1:
            return False

        if not self.filter_boxes:
            return True

        if height < self.min_h_frac * frame_height:
            return False

        if height > self.max_h_frac * frame_height:
            return False

        aspect = height / max(width, 1.0)

        if aspect < self.min_aspect or aspect > self.max_aspect:
            return False

        return True

    def track_people(self, frame):
        if frame is None or frame.size == 0:
            return []

        original_height, original_width = frame.shape[:2]

        inference_source = self._apply_ignore_regions(frame)

        inference_frame, crop_x, crop_y, scale_x, scale_y = (
            self._prepare_inference_frame(inference_source)
        )

        results = self.model.track(
            inference_frame,
            **self.kwargs
        )

        self.frame_count += 1

        if not results:
            return []

        result = results[0]

        if result.boxes is None or len(result.boxes) == 0:
            return []

        # Read detections even when ByteTrack has not assigned IDs.
        # Use -1 temporarily for untracked detections.
        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()

        if result.boxes.id is not None:
            ids = result.boxes.id.int().cpu().numpy()
        else:
            ids = np.full(len(boxes), -1, dtype=np.int32)

        count = min(len(ids), len(boxes), len(confs))

        if count == 0:
            return []

        if result.keypoints is not None:
            kps = result.keypoints.xy.cpu().numpy()

            if result.keypoints.conf is not None:
                kconf = result.keypoints.conf.cpu().numpy()
            else:
                kconf = np.ones(kps.shape[:2], dtype=np.float32)
        else:
            kps = np.zeros((count, 17, 2), dtype=np.float32)
            kconf = np.zeros((count, 17), dtype=np.float32)

        output = []
        valid_count = 0

        for i in range(count):
            raw_id = int(ids[i])

            # Untracked detections cannot safely enter ID stitching.
            if raw_id < 0:
                continue

            box = np.asarray(boxes[i], dtype=np.float32).copy()

            # Convert boxes to original-frame coordinates.
            box[[0, 2]] = box[[0, 2]] * scale_x + crop_x
            box[[1, 3]] = box[[1, 3]] * scale_y + crop_y

            box[[0, 2]] = np.clip(
                box[[0, 2]], 0, original_width
            )
            box[[1, 3]] = np.clip(
                box[[1, 3]], 0, original_height
            )

            confidence = float(confs[i])

            if not self._valid_box(box, original_height):
                continue

            if i < len(kps):
                keypoints = np.asarray(
                    kps[i], dtype=np.float32
                ).copy()

                keypoint_conf = np.asarray(
                    kconf[i], dtype=np.float32
                ).copy()

                keypoints[:, 0] = (
                    keypoints[:, 0] * scale_x + crop_x
                )
                keypoints[:, 1] = (
                    keypoints[:, 1] * scale_y + crop_y
                )

                keypoints[:, 0] = np.clip(
                    keypoints[:, 0], 0, original_width
                )
                keypoints[:, 1] = np.clip(
                    keypoints[:, 1], 0, original_height
                )

            else:
                keypoints = np.zeros((17, 2), dtype=np.float32)
                keypoint_conf = np.zeros(17, dtype=np.float32)

            if keypoints.shape != (17, 2):
                keypoints = np.zeros((17, 2), dtype=np.float32)
                keypoint_conf = np.zeros(17, dtype=np.float32)

            detection = Detection(
                track_id=raw_id,
                box=box,
                conf=confidence,
                kps=keypoints,
                kconf=keypoint_conf
            )

            output.append((
                raw_id,
                box,
                confidence,
                detection
            ))

            valid_count += 1

        if self.debug and self.frame_count % 30 == 0:
            print(
                f"[Tracker] Frame {self.frame_count}: "
                f"YOLO boxes={len(boxes)}, "
                f"ByteTrack IDs={np.sum(ids >= 0)}, "
                f"valid output={valid_count}"
            )

        return output
