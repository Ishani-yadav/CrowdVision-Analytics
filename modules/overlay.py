"""Clean visualization: person bounding boxes and stable IDs only."""

import cv2


BOX_COLOR = (70, 230, 150)   # Green
TEXT_COLOR = (15, 25, 20)    # Dark text
LABEL_COLOR = (70, 230, 150)


def _scale(frame):
    return max(1.0, frame.shape[0] / 1000.0)


def _thickness(frame):
    return max(1, int(round(2 * _scale(frame))))


def _clip_box(box, frame):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in box]

    x1 = max(0, min(x1, w - 1))
    x2 = max(0, min(x2, w - 1))
    y1 = max(0, min(y1, h - 1))
    y2 = max(0, min(y2, h - 1))

    if x2 <= x1 or y2 <= y1:
        return None

    return x1, y1, x2, y2


def color_for(tid):
    """Use one consistent color for every person."""
    return BOX_COLOR


def draw_zones(frame, zones, style="outline"):
    """Zones are disabled in the visualization."""
    return


def draw_trail(frame, pts, color):
    """Person trails are disabled in the visualization."""
    return


def draw_skeletons(frame, dets, style="clean", thr=0.5,
                   box_style="modern"):
    """Pose skeletons are disabled in the visualization."""
    return


def draw_person(frame, det, action=None, zone=None, dwell=None,
                trail_pts=None, show_skeleton=False, style="modern",
                show_trail=False):
    """Draw only a bounding box and stable person ID."""

    box = _clip_box(det.box, frame)

    if box is None:
        return

    x1, y1, x2, y2 = box
    scale = _scale(frame)
    thickness = _thickness(frame)

    # Person bounding box
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        BOX_COLOR,
        thickness,
        cv2.LINE_AA,
    )

    # Stable ID label
    person_id = det.track_id

    if person_id is None:
        return

    label = f"ID {person_id}"

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65 * scale
    font_thickness = max(1, int(round(1.5 * scale)))

    (text_w, text_h), baseline = cv2.getTextSize(
        label, font, font_scale, font_thickness
    )

    padding = max(4, int(round(6 * scale)))
    label_w = text_w + 2 * padding
    label_h = text_h + baseline + 2 * padding

    # Put label above the bounding box, or inside if near top edge.
    label_x = max(0, min(x1, frame.shape[1] - label_w))

    if y1 >= label_h:
        label_y = y1 - label_h
    else:
        label_y = y1

    label_y = max(0, min(label_y, frame.shape[0] - label_h))

    cv2.rectangle(
        frame,
        (label_x, label_y),
        (label_x + label_w, label_y + label_h),
        LABEL_COLOR,
        -1,
    )

    cv2.putText(
        frame,
        label,
        (label_x + padding, label_y + padding + text_h),
        font,
        font_scale,
        TEXT_COLOR,
        font_thickness,
        cv2.LINE_AA,
    )


def draw_tentative(frame, box):
    """Do not display unconfirmed detections.""" 
    return


def draw_hud(frame, fps, n_people, zone_counts):
    """FPS and zone information are disabled."""
    return