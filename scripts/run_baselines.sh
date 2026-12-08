#!/bin/bash
# The two reference rows of the main table, both Gemini-3.7-Flash at its main-table settings.
set -euo pipefail

# Blind: the question alone, no video.
python inference.py --model gemini-3.7-flash --no_video \
  --model_args thinking_level=medium

# Single-Frame: a 1-second clip of each clip's middle frame.
python utils/make_center_frame_clips.py
python inference.py --model gemini-3.7-flash --video_root data/center_frame_clips --tag center-frame \
  --model_args fps=1 media_resolution=high thinking_level=medium include_thoughts=true
