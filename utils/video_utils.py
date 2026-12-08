'''
Frame extraction for GPT, which takes images: each clip is sampled at a fixed rate into JPEGs.

    python -m utils.video_utils --clips_dir data/clips --output_dir data/frames_fps2_768px
'''
import json
import os

from decord import VideoReader, cpu
from PIL import Image


def extract_frames(video_path, out_dir, fps=2.0, max_side=768, jpeg_quality=85, overwrite=False):
    '''Save every round(src_fps / fps)-th frame as a JPEG, longest side at most max_side (None = native).
    frames.json, written last, marks a finished clip. Returns the frame paths.'''
    meta_path = os.path.join(out_dir, "frames.json")
    if not overwrite and os.path.exists(meta_path):
        with open(meta_path) as f:
            return [os.path.join(out_dir, name) for name in json.load(f)["frames"]]

    # num_threads=1: decord's threaded decoder fails on some Ego4D clips
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    src_fps = vr.get_avg_fps()
    step = max(1, round(src_fps / fps))
    indices = list(range(0, len(vr), step))
    frames = vr.get_batch(indices).asnumpy()

    os.makedirs(out_dir, exist_ok=True)
    names = []
    for i, frame in enumerate(frames):
        img = Image.fromarray(frame)
        if max_side is not None and max(img.size) > max_side:
            scale = max_side / max(img.size)
            img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BILINEAR)
        name = f"frame_{i:03d}.jpg"
        img.save(os.path.join(out_dir, name), format="JPEG", quality=jpeg_quality)
        names.append(name)

    meta = {
        "video_path": video_path,
        "src_fps": src_fps,
        "fps": fps,
        "max_side": max_side,
        "jpeg_quality": jpeg_quality,
        "size": list(img.size),
        "frame_indices": indices,
        "timestamps": [round(idx / src_fps, 3) for idx in indices],
        "frames": names,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1)
    return [os.path.join(out_dir, name) for name in names]


if __name__ == "__main__":
    # Every clip in --clips_dir -> --output_dir/<clip_id>/; --num_shards splits the work across jobs.
    import glob
    import time
    from argparse import ArgumentParser

    from tqdm import tqdm

    parser = ArgumentParser()
    parser.add_argument("--clips_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--max_side", type=int, default=768, help="Longest frame side in px; 0 keeps native resolution")
    parser.add_argument("--jpeg_quality", type=int, default=85)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N clips of this shard (for timing)")
    parser.add_argument("-ow", "--overwrite", action="store_true")
    args = parser.parse_args()

    clips = sorted(glob.glob(os.path.join(args.clips_dir, "*.mp4")))[args.shard_id::args.num_shards][:args.limit]
    print(f"Shard {args.shard_id}/{args.num_shards}: {len(clips)} clips")
    start, failed = time.time(), []
    for clip in tqdm(clips):
        clip_id = os.path.splitext(os.path.basename(clip))[0]
        try:
            extract_frames(clip, os.path.join(args.output_dir, clip_id), fps=args.fps,
                           max_side=args.max_side or None, jpeg_quality=args.jpeg_quality, overwrite=args.overwrite)
        except Exception as e:
            print(f"  FAILED {clip_id}: {e}")
            failed.append(clip_id)
    print(f"Done in {time.time() - start:.0f}s ({len(clips) - len(failed)} ok, {len(failed)} failed)")
