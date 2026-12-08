#!/bin/bash
# The visual-budget figure: frame rate x per-frame resolution, for Qwen3.5-27B and Gemini-3.7-Flash.
#   scripts/run_visual_budget.sh [qwen|gemini]   no argument runs both
set -euo pipefail
WHICH=${1:-all}

if [[ $WHICH == all || $WHICH == qwen ]]; then
  # tpf = visual tokens per 2-frame step; max_pixels bounds the whole 20 s clip (32x32 px per token).
  for fps in 1 2 4 8; do
    for tpf in 128 256 512 1024; do
      px=$((tpf * 20 * fps))
      infra="max_model_len=49152"
      ((px >= 40960)) && infra="$infra max_num_batched_tokens=49152"
      ((px >= 81920)) && infra="$infra gpu_memory_utilization=0.7"
      ((px >= 163840)) && infra="max_model_len=98304 max_num_batched_tokens=98304 gpu_memory_utilization=0.7"
      echo "=== qwen35_27b fps=$fps tpf=$tpf"
      # shellcheck disable=SC2086
      python inference.py --model qwen35_27b --tag "tpf$tpf" \
        --model_args fps=$fps max_pixels=$((px * 1024)) $infra
    done
  done
fi

if [[ $WHICH == all || $WHICH == gemini ]]; then
  for fps in 1 2 4 8; do
    for res in low high; do
      echo "=== gemini-3.7-flash fps=$fps res=$res"
      python inference.py --model gemini-3.7-flash \
        --model_args fps=$fps media_resolution=$res thinking_level=medium include_thoughts=true
    done
  done
  # Agentic: the model loads the frames itself through a tool, at high and at the default resolution.
  echo "=== gemini-3.7-flash agentic"
  python inference.py --model gemini-3.7-flash --model_args media_processing=agentic fps=None media_resolution=high include_thoughts=true
  python inference.py --model gemini-3.7-flash --model_args media_processing=agentic fps=None include_thoughts=true
fi
