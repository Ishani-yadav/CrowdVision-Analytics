"""Cut a short, browser-friendly demo video from the processed output.

    python tools/make_demo.py                       # 60 s starting at 5 s -> output/demo.mp4
    python tools/make_demo.py --start 10 --duration 45

Needs ffmpeg: either installed on your system, or run  pip install imageio-ffmpeg
"""
import argparse
import os
import shutil
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--input", default="output/tracked_video.mp4")
ap.add_argument("--output", default="output/demo.mp4")
ap.add_argument("--start", type=float, default=5)
ap.add_argument("--duration", type=float, default=60)
args = ap.parse_args()

ffmpeg = shutil.which("ffmpeg")
if not ffmpeg:
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit("ffmpeg not found. Run:  pip install imageio-ffmpeg")
if not os.path.exists(args.input):
    raise SystemExit(f"{args.input} not found. Run python main.py first.")

subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-ss", str(args.start), "-i", args.input,
                "-t", str(args.duration), "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                "-crf", "23", "-preset", "veryfast", "-an", "-movflags", "+faststart", args.output],
               check=True)
print(f"Saved {args.output}  ({args.duration:.0f} s starting at {args.start:.0f} s)")
