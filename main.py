
"""CrowdVision pipeline:
YOLO Pose -> ByteTrack -> ID stitching -> zones -> actions -> overlay + logs.
"""

import argparse
import json
import os
import time
from dataclasses import replace

import cv2
import yaml

from modules.actions import ActionRecognizer
from modules.id_stitcher import IDStitcher
from modules.logger import EventLogger
from modules.motion import MotionTracker
from modules.overlay import (
    draw_hud,
    draw_person,
    draw_skeletons,
    draw_tentative,
    draw_zones,
)
from modules.tracker import PersonTracker
from modules.zones import ZoneAnalytics


def pick_device():
    """Select the best available inference device."""
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"

        if torch.cuda.is_available():
            return 0

    except ImportError:
        pass

    return "cpu"


def load_config(path):
    """Load and validate the YAML configuration."""
    with open(path, "r", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    if not isinstance(cfg, dict):
        raise ValueError("Invalid configuration file.")

    required = ("video", "model", "actions", "zones", "trails")

    for key in required:
        if key not in cfg:
            raise KeyError(f"Missing configuration section: {key}")

    ignore_regions = cfg["model"].get("ignore_regions", [])

    if not isinstance(ignore_regions, list):
        raise ValueError("model.ignore_regions must be a list.")

    for region in ignore_regions:
        points = region.get("points", [])

        if len(points) < 3:
            raise ValueError(
                f"Ignore region '{region.get('name', 'unnamed')}' "
                "must contain at least 3 polygon points."
            )

        for point in points:
            if (
                len(point) != 2
                or not all(0.0 <= float(v) <= 1.0 for v in point)
            ):
                raise ValueError(
                    f"Invalid normalized coordinates in "
                    f"ignore region '{region.get('name', 'unnamed')}'."
                )

    return cfg


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--input")
    parser.add_argument("--output")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after N source frames.",
    )

    args = parser.parse_args()

    if args.max_frames < 0:
        parser.error("--max-frames cannot be negative.")

    cfg = load_config(args.config)

    video_cfg = cfg["video"]
    model_cfg = cfg["model"]
    action_cfg = cfg["actions"]

    input_path = args.input or video_cfg["input"]
    output_path = args.output or video_cfg["output"]

    stride = max(1, int(model_cfg.get("stride", 1)))

    output_files = (
        output_path,
        video_cfg["events_json"],
        video_cfg["events_csv"],
        video_cfg["dwell_summary"],
        video_cfg.get("tracks_summary", "output/tracks_summary.json"),
    )

    for path in output_files:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Invalid input video dimensions.")

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps / stride,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(
            f"Could not create output video: {output_path}"
        )

    # ----------------------------------------------------------
    # Initialize pipeline modules
    # ----------------------------------------------------------

    detector = PersonTracker(
        model_cfg,
        device=pick_device(),
    )

    # Load ID stitching parameters from config.yaml.
    stitch_cfg = model_cfg.get("stitch", {})

    stitcher = IDStitcher(
        min_hits=model_cfg.get("min_hits", 5),
        max_gap=stitch_cfg.get("max_gap", 4.0),
        base_radius_bh=stitch_cfg.get("base_radius_bh", 0.6),
        speed_bh=stitch_cfg.get("speed_bh", 0.8),
        max_appearance=stitch_cfg.get("max_appearance", 0.55),
        size_ratio=tuple(
            stitch_cfg.get("size_ratio", [0.6, 1.7])
        ),
        ambiguity_margin=stitch_cfg.get(
            "ambiguity_margin", 0.12
        ),
    )

    motion = MotionTracker(
        trail_len=cfg["trails"]["length"],
        smooth_window=cfg["trails"]["smooth_window"],
        loiter_seconds=action_cfg["loiter_seconds"],
        loiter_radius_bh=action_cfg["loiter_radius_bh"],
        speed_window=action_cfg.get("speed_window_sec", 0.5),
    )

    zones = ZoneAnalytics(
        cfg["zones"],
        width,
        height,
    )

    actions = ActionRecognizer(action_cfg)

    logger = EventLogger(
        cfg.get("logging", {}).get("include_event_type", True)
    )

    display_cfg = cfg.get("display", {})

    skeleton_style = display_cfg.get(
        "skeleton",
        "clean" if display_cfg.get("show_skeleton", True) else "off",
    )

    zone_style = display_cfg.get("zones", "outline")
    box_style = display_cfg.get("box_style", "modern")
    show_trails = display_cfg.get("show_trails", True)
    show_unconfirmed = display_cfg.get("show_unconfirmed", False)

    last_action = {}

    # stable ID -> [first timestamp, last timestamp, frame count]
    life = {}

    ema_dt = None
    detection_time = 0.0
    processed = 0
    frame_idx = 0

    print(
        f"Processing {input_path} "
        f"({width}x{height} @ {fps:.1f} FPS, stride {stride})"
    )

    print(
        f"Configured ignore regions: "
        f"{len(model_cfg.get('ignore_regions', []))}"
    )

    print(
        f"ID stitching: max_gap={stitcher.max_gap}, "
        f"base_radius_bh={stitcher.base_radius_bh}, "
        f"speed_bh={stitcher.speed_bh}, "
        f"max_appearance={stitcher.max_app}"
    )

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                break

            if args.max_frames and frame_idx >= args.max_frames:
                break

            frame_idx += 1

            if (frame_idx - 1) % stride:
                continue

            frame_start = time.perf_counter()
            timestamp = (frame_idx - 1) / fps

            # --------------------------------------------------
            # MODULE 1: YOLO detection + ByteTrack + ID stitching
            # --------------------------------------------------

            detection_start = time.perf_counter()

            raw = detector.track_people(frame)

            detection_time += (
                time.perf_counter() - detection_start
            )

            tracks = stitcher.update(
                timestamp,
                frame,
                raw,
            )

            # Only valid, confirmed stable IDs enter analytics.
            valid_tracks = []

            for track in tracks:
                if len(track) < 4:
                    continue

                sid, box, confidence, detection = track[:4]

                if sid is None or detection is None:
                    continue

                try:
                    sid = int(sid)
                except (TypeError, ValueError):
                    continue

                valid_tracks.append(
                    (sid, box, confidence, detection)
                )

            dets = [
                replace(detection, track_id=sid)
                for sid, _, _, detection in valid_tracks
            ]

            # --------------------------------------------------
            # MODULE 2: Motion, actions, zones and event logging
            # --------------------------------------------------

            info = {}

            for detection in dets:
                tid = detection.track_id

                if tid is None:
                    continue

                life_entry = life.setdefault(
                    tid,
                    [timestamp, timestamp, 0],
                )

                life_entry[1] = timestamp
                life_entry[2] += 1

                motion.update(
                    tid,
                    timestamp,
                    detection,
                )

                action = actions.update(
                    tid,
                    detection,
                    motion.speed_bh(tid),
                    motion.is_loitering(tid),
                )

                zone_events = zones.update(
                    tid,
                    detection.foot,
                    timestamp,
                )

                zone = zones.current_zone(tid)
                dwell = zones.dwell_in(tid, zone)

                if (
                    action != "Unknown"
                    and action != last_action.get(tid)
                ):
                    logger.log(
                        timestamp,
                        tid,
                        zone,
                        action,
                        dwell,
                        "action_change",
                    )

                    last_action[tid] = action

                for event in zone_events:
                    logger.log(
                        timestamp,
                        tid,
                        event["zone"],
                        action,
                        event["dwell"],
                        event["event"],
                    )

                info[tid] = (action, zone, dwell)

            # Expire zone records.
            for event in zones.expire(timestamp):
                tid = event["track_id"]

                if tid is None:
                    continue

                logger.log(
                    timestamp,
                    tid,
                    event["zone"],
                    last_action.get(tid, "Unknown"),
                    event["dwell"],
                    event["event"],
                )

            # Expire motion records.
            for tid in motion.expire(timestamp):
                actions.forget(tid)
                last_action.pop(tid, None)

            # --------------------------------------------------
            # MODULE 3: Visualization
            # --------------------------------------------------

            draw_zones(
                frame,
                zones.zones,
                zone_style,
            )

            draw_skeletons(
                frame,
                dets,
                skeleton_style,
                box_style=box_style,
            )

            for detection in dets:
                tid = detection.track_id

                if tid not in info:
                    continue

                action, zone, dwell = info[tid]

                draw_person(
                    frame,
                    detection,
                    action,
                    zone,
                    dwell,
                    motion.smooth_trail(tid),
                    False,
                    box_style,
                    show_trails,
                )

            # Display unconfirmed raw tracks separately.
            if show_unconfirmed:
                confirmed_raw = {
                    int(detection.track_id)
                    for _, _, _, detection in valid_tracks
                    if detection.track_id is not None
                }

                for raw_id, box, _, _ in raw:
                    if raw_id not in confirmed_raw:
                        draw_tentative(frame, box)

            draw_hud(
                frame,
                1.0 / ema_dt if ema_dt else 0.0,
                len(dets),
                zones.people_per_zone(),
            )

            writer.write(frame)

            # --------------------------------------------------
            # Performance statistics
            # --------------------------------------------------

            elapsed = time.perf_counter() - frame_start

            ema_dt = (
                elapsed
                if ema_dt is None
                else 0.9 * ema_dt + 0.1 * elapsed
            )

            processed += 1

            if processed % 15 == 0:
                current_fps = (
                    1.0 / ema_dt if ema_dt else 0.0
                )

                print(
                    f"Processed {processed} frames | "
                    f"FPS: {current_fps:.2f} | "
                    f"people: {len(dets)} | "
                    f"raw IDs: {len(stitcher.raw_seen)} | "
                    f"stable IDs: {stitcher.n_stable}"
                )

    finally:
        cap.release()
        writer.release()

    # ----------------------------------------------------------
    # Finalize analytics and save outputs
    # ----------------------------------------------------------

    for event in zones.flush():
        tid = event["track_id"]

        if tid is None:
            continue

        logger.log(
            frame_idx / fps,
            tid,
            event["zone"],
            last_action.get(tid, "Unknown"),
            event["dwell"],
            event["event"],
        )

    logger.save(
        video_cfg["events_json"],
        video_cfg["events_csv"],
    )

    with open(
        video_cfg["dwell_summary"],
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            zones.summary(),
            file,
            indent=2,
        )

    tracks_path = video_cfg.get(
        "tracks_summary",
        "output/tracks_summary.json",
    )

    os.makedirs(
        os.path.dirname(tracks_path) or ".",
        exist_ok=True,
    )

    with open(
        tracks_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            {
                str(key): {
                    "first_sec": round(value[0], 2),
                    "last_sec": round(value[1], 2),
                    "seconds": round(value[1] - value[0], 2),
                    "frames": value[2],
                }
                for key, value in sorted(life.items())
            },
            file,
            indent=2,
        )

    short_tracks = [
        key
        for key, value in life.items()
        if value[1] - value[0] < 2.0
    ]

    total = max(processed, 1)

    print("\nProcessing completed!")
    print(f"Frames processed   : {processed}")
    print(f"Raw tracker IDs    : {len(stitcher.raw_seen)}")
    print(f"Stable IDs (final) : {stitcher.n_stable}")
    print(
        f"IDs lasting >= 2 s : "
        f"{len(life) - len(short_tracks)}"
    )
    print(f"Short-lived IDs    : {len(short_tracks)}")
    print(f"Events logged      : {len(logger.events)}")
    print(
        f"Model-only speed   : "
        f"{total / max(detection_time, 1e-9):.1f} FPS"
    )
    print(
        f"Full pipeline speed: "
        f"{1.0 / max(ema_dt or 1.0, 1e-9):.1f} FPS"
    )
    print(
        f"Outputs            : {output_path}, "
        f"{video_cfg['events_json']}, "
        f"{video_cfg['events_csv']}"
    )


if __name__ == "__main__":
    main()
