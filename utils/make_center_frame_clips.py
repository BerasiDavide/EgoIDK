'''
Build the one-frame clips of the Single-Frame baseline: the middle frame of each clip, encoded as a
1 s video at 1 fps (so it is tokenized like a frame of a video run), into data/center_frame_clips/.

    python utils/make_center_frame_clips.py
    python inference.py --model gemini-3.7-flash --video_root data/center_frame_clips --tag center-frame \
        --model_args fps=1 media_resolution=high thinking_level=medium include_thoughts=true
'''
import os
import subprocess
import sys

sys.path.append(".")

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor

from benchmark import BENCH_FILE, EgoIDK


def build_clip(src, dst):
    '''Encode one clip; True on success.'''
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", src],
        capture_output=True, text=True,
    )
    if probe.returncode != 0:
        print(f"  FAILED {os.path.basename(src)}: {probe.stderr.strip()[:160]}")
        return False
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-ss", f"{float(probe.stdout) / 2:.3f}", "-i", src,
        "-frames:v", "1", "-r", "1",     # one frame at 1 fps: a 1 s clip
        "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p",
        "-an",
        dst,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  FAILED {os.path.basename(src)}: {result.stderr.strip()[:160]}")
        return False
    return True


def main():
    parser = ArgumentParser()
    parser.add_argument("--data_file", type=str, default=BENCH_FILE, help="Benchmark file (egoidk.json)")
    parser.add_argument("--output_dir", type=str, default="data/center_frame_clips",
                        help="Directory to write the one-frame clips into")
    parser.add_argument("--workers", type=int, default=8, help="ffmpeg processes run in parallel")
    parser.add_argument("-ow", "--overwrite", action="store_true", help="Rebuild clips that already exist")
    args = parser.parse_args()

    bench = EgoIDK(data_file=args.data_file)
    bench.check_videos()
    os.makedirs(args.output_dir, exist_ok=True)
    dst = lambda clip_id: os.path.join(args.output_dir, f"{clip_id}.mp4")

    clip_ids = [row["question_id"] for row in bench.annotations]
    todo = [c for c in clip_ids if args.overwrite or not os.path.isfile(dst(c))]
    print(f"{len(clip_ids)} clips, {len(clip_ids) - len(todo)} already present, {len(todo)} to build")

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(
            lambda c: build_clip(bench.video_path(c), dst(c)), todo))

    print(f"Done: {sum(results)} built, {len(results) - sum(results)} failed -> {args.output_dir}")


if __name__ == "__main__":
    main()
