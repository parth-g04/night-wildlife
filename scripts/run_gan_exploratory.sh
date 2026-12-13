#!/usr/bin/env bash
# Train one exploratory study and evaluate each published checkpoint sequentially.
set -euo pipefail

if (( $# < 10 || $# > 11 )); then
  echo 'Usage: bash scripts/run_gan_exploratory.sh STUDY STYLE DATASET ADMISSION BENCHMARK RUN TRAIN_PAIRS VAL_PAIRS CONSTANT DECAY [--v1-init]' >&2
  exit 2
fi

study=$1 style=$2 dataset=$3 admission=$4 benchmark=$5 run=$6 pairs=$7 count=$8 constant=$9 decay=${10}
shift 10
initial=()
if (( $# )); then
  [[ $1 == --v1-init ]] || exit 2
  initial=($1)
fi
gan=(python -u scripts/gan_screened.py --study-id "$study")
"${gan[@]}" train --style "$style" --dataset-id "$dataset" --exploratory-admission-id "$admission" \
  --benchmark-id "$benchmark" --run-id "$run" --limit "$pairs" --count "$count" --epochs "$constant" "$decay" "${initial[@]}"
for (( epoch=5; epoch<=constant+decay; epoch+=5 )); do
  "${gan[@]}" evaluate --style "$style" --run-id "$run" --count "$count" --epoch "$epoch"
done
