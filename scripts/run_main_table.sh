#!/bin/bash
# The main-table runs (Tab. 2), at the adapters' defaults (2 fps; open models greedy, thinking off) plus
# the settings below. Run from the repo root.
#   scripts/run_main_table.sh [model ...]            no argument runs every model
#   PROMPT=plain scripts/run_main_table.sh ...       the plain prompt (abstention-hint figure)
#   PROMPT=diagnosis scripts/run_main_table.sh ...   the reason-diagnosis prompt, on unanswerable questions
# Score with `python score.py --responses_path <run>.json` (add --diagnosis for reason-diagnosis runs).
set -euo pipefail
PROMPT=${PROMPT:-hint}

ORDER=(qwen25vl_7b qwen3vl_8b qwen35_4b qwen35_9b qwen35_27b qwen35_35b_a3 internvl35_4b internvl35_8b
       internvl35_38b internvl35_30b_a3b internvideo3_8b molmo2_8b gemma4_31b
       gpt-6-luna gpt-6-astra gemini-3.7-flash gemini-4-argon)
declare -A ARGS=(
  [gemini-3.7-flash]="media_resolution=high thinking_level=medium include_thoughts=true"
  [gemini-4-argon]="media_resolution=high"
)

EXTRA=()
[ "$PROMPT" = diagnosis ] && EXTRA=(--unanswerable_only)
MODELS=("$@")
[ ${#MODELS[@]} -eq 0 ] && MODELS=("${ORDER[@]}")

for m in "${MODELS[@]}"; do
  [[ " ${ORDER[*]} " == *" $m "* ]] || { echo "Unknown model $m. Known: ${ORDER[*]}"; exit 1; }
  echo "=== $m ($PROMPT)"
  # shellcheck disable=SC2086
  python inference.py --model "$m" --prompt "$PROMPT" "${EXTRA[@]}" ${ARGS[$m]:+--model_args ${ARGS[$m]}}
done
