#!/usr/bin/env bash
# Timing measurements: CTFAlign lenient2, MDPAlign fuzzy, SimAlign
# Model: Qwen3-Embedding-4B | en-ja documents dev | w=8 k=150

OUT="results/timing_enja_dev.txt"
COMMON=(--model_name Qwen3-Embedding-4B --granularity documents
        --lang_pair en-ja --split dev --best_layer_only)

mkdir -p results
{
  echo "Timing: en-ja documents dev"
  echo "Model: Qwen3-Embedding-4B | Date: $(date)"
  echo "========================================="
} > "$OUT"

run_timed() {
    local label="$1"; shift
    printf '\n=== %s ===\n' "$label" >> "$OUT"
    { time python scripts/get_predictions.py "$@"; } >> "$OUT" 2>&1
}

run_timed "SimAlign argmax"           "${COMMON[@]}" --method simalign-argmax
run_timed "SimAlign itermax"          "${COMMON[@]}" --method simalign-itermax --max_count 2
run_timed "MDPAlign fuzzy argmax"     "${COMMON[@]}" --method simalign-argmax  --mask mdpalign_fuzzy --k 150
run_timed "MDPAlign fuzzy itermax"    "${COMMON[@]}" --method simalign-itermax --max_count 2 --mask mdpalign_fuzzy --k 150
run_timed "CTFAlign lenient2 argmax"  "${COMMON[@]}" --method simalign-argmax  --mask ctfalign --k 8
run_timed "CTFAlign lenient2 itermax" "${COMMON[@]}" --method simalign-itermax --max_count 2 --mask ctfalign --k 8

printf '\nDone: %s\n' "$(date)" >> "$OUT"
echo "Timing written to $OUT"
