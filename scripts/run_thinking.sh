#!/bin/bash
# The thinking-enabled runs (thinking table), at each vendor's recommended sampling settings.
#   scripts/run_thinking.sh [model ...]   no argument runs every model
set -euo pipefail

QWEN35="enable_thinking=true max_output_tokens=8192 temperature=1.0 top_p=0.95 top_k=20 min_p=0.0 presence_penalty=1.5 repetition_penalty=1.0"
INTERNVL="enable_thinking=true max_output_tokens=8192 temperature=0.6 top_p=0.95 top_k=50"
declare -A ARGS=(
  [qwen35_4b]=$QWEN35
  [qwen35_9b]=$QWEN35
  [qwen35_27b]=$QWEN35
  [qwen35_35b_a3]=$QWEN35
  [internvl35_4b]=$INTERNVL
  [internvl35_8b]=$INTERNVL
  [internvl35_38b]=$INTERNVL
  [internvl35_30b_a3b]=$INTERNVL
  [gemma4_31b]="enable_thinking=true max_output_tokens=8192 skip_special_tokens=false temperature=1.0 top_p=0.95 top_k=64"
  [gemini-3.7-flash]="media_resolution=high thinking_level=high include_thoughts=true"
  [gemini-4-argon]="media_resolution=high thinking_level=high include_thoughts=true"
)
ORDER=(qwen35_4b qwen35_9b qwen35_27b qwen35_35b_a3 internvl35_4b internvl35_8b internvl35_38b
       internvl35_30b_a3b gemma4_31b gemini-3.7-flash gemini-4-argon)

MODELS=("$@")
[ ${#MODELS[@]} -eq 0 ] && MODELS=("${ORDER[@]}")
for m in "${MODELS[@]}"; do
  [[ -v ARGS[$m] ]] || { echo "Unknown model $m. Known: ${ORDER[*]}"; exit 1; }
  echo "=== $m"
  # shellcheck disable=SC2086
  python inference.py --model "$m" --model_args ${ARGS[$m]}
done
