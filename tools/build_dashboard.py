"""Build the review dashboard from your pipeline outputs.

    python tools/build_dashboard.py
    python tools/build_dashboard.py --fps-model 7.6 --fps-pipeline 6.9

Reads   output/events.json, tracks_summary.json, dwell_summary.json, tracked_video.mp4, config.yaml
Writes  dashboard/data.js and dashboard/video.mp4   (index.html is already in dashboard/)
Then open dashboard/index.html by double-clicking it. No server needed.

The video is re-encoded to H.264 with ffmpeg because browsers cannot play the MPEG-4 Part 2
video that OpenCV writes. Install a bundled ffmpeg once with:  pip install imageio-ffmpeg
Fragment IDs (lived < --min-seconds and not alive at the end of the video) are left out,
the same rule as tools/clean_events.py.
"""
import argparse
import datetime
import json
import os
import shutil
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--output-dir", default="output")
ap.add_argument("--video", default=None, help="processed video (default: <output-dir>/tracked_video.mp4)")
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--out", default="dashboard")
ap.add_argument("--min-seconds", type=float, default=1.0)
ap.add_argument("--fps-model", type=float, default=None)
ap.add_argument("--fps-pipeline", type=float, default=None)
args = ap.parse_args()

o = lambda n: os.path.join(args.output_dir, n)
src_video = args.video or o("tracked_video.mp4")

def find_ffmpeg():
    """ffmpeg on PATH, else the copy bundled with `pip install imageio-ffmpeg`."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return None


# ---- zones and their colors (config uses BGR for OpenCV; the web needs RGB hex) ----
zones, source_name = [], "video"
if os.path.exists(args.config):
    import yaml
    cfg = yaml.safe_load(open(args.config))
    source_name = os.path.basename(cfg.get("video", {}).get("input", "video"))
    for z in cfg["zones"]["polygons"]:
        b, g, r = z.get("color", [0, 255, 0])
        zones.append({"name": z["name"], "color": "#%02x%02x%02x" % (r, g, b)})

# ---- tracks, events, dwell ----
tracks = json.load(open(o("tracks_summary.json")))
events = json.load(open(o("events.json")))
dwell = json.load(open(o("dwell_summary.json")))
video_end = max(v["last_sec"] for v in tracks.values())
drop = {k for k, v in tracks.items() if v["seconds"] < args.min_seconds and v["last_sec"] < video_end - 0.3}
tracks = {k: v for k, v in tracks.items() if k not in drop}
events = [e for e in events if str(e["track_id"]) not in drop]
dwell = {k: v for k, v in dwell.items() if k not in drop}
for e in events:                                   # zones seen in the log but missing in config
    if e["zone"] != "None" and e["zone"] not in {z["name"] for z in zones}:
        zones.append({"name": e["zone"], "color": "#4C7FBF"})
print(f"Kept {len(tracks)} people, dropped {len(drop)} fragments, {len(events)} events")

# ---- video ----
os.makedirs(args.out, exist_ok=True)
dst_video = os.path.join(args.out, "video.mp4")
duration = video_end
if os.path.exists(src_video):
    FFMPEG = find_ffmpeg()
    if FFMPEG:
        print("Re-encoding video for the browser (H.264) ...")
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", src_video, "-vcodec", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "veryfast", "-an",
                        "-movflags", "+faststart", dst_video], check=True)
    else:
        shutil.copy(src_video, dst_video)
        print("WARNING: ffmpeg not found, so the video was copied as is. Most browsers cannot play it.\n"
              "         Run `brew install ffmpeg` and build again.")
    try:
        import cv2
        c = cv2.VideoCapture(dst_video)
        fps, n = c.get(cv2.CAP_PROP_FPS), c.get(cv2.CAP_PROP_FRAME_COUNT)
        if fps and n:
            duration = max(duration, n / fps)
    except ImportError:
        pass
else:
    print(f"WARNING: {src_video} not found, so the dashboard will have no video.")

data = {
    "meta": {"source": source_name, "video": "video.mp4", "duration": round(duration, 2),
             "fps_model": args.fps_model, "fps_pipeline": args.fps_pipeline,
             "generated": datetime.date.today().isoformat()},
    "zones": zones, "events": events, "tracks": tracks, "dwell": dwell,
}
with open(os.path.join(args.out, "data.js"), "w") as f:
    f.write("window.CV = " + json.dumps(data) + ";\n")
print(f"Done. Open {os.path.join(args.out, 'index.html')} in your browser.")
