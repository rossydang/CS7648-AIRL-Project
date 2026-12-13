#!/usr/bin/env bash
# Re-run the experiment from the frozen code snapshot and inputs, then compare
# with the saved results. Usage: ./reproduce.sh [--retrain-airl]
set -euo pipefail
cd "$(dirname "$0")"
OUT=rerun
rm -rf "$OUT"
mkdir -p "$OUT"
MODEL=inputs/airl_source/airl_model.npz

if [[ "${1:-}" == "--retrain-airl" ]]; then
  # Retrains source AIRL (seed 42). Matches the frozen model to ~1e-10, not bit-for-bit.
  python code/train_airl.py --grid-size 5 --iterations 150 --seed 42 \
    --data-root inputs/data --output "$OUT/airl_source"
  MODEL="$OUT/airl_source/airl_model.npz"
fi

sha256sum -c manifest.sha256 --quiet
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s code -p 'test_transfer_policy.py'
PYTHONDONTWRITEBYTECODE=1 python code/transfer_policy.py \
  --grid-size 5 --model "$MODEL" --data-root inputs/data \
  --alphas 1 2 4 8 16 32 64 --betas 0 0.5 1 2 4 8 --prior 1.0 \
  --tune-episodes 500 --test-episodes 2000 --max-steps 60 \
  --tune-seed 1000 --test-seed 5000 --dynamics-seed 2026 \
  --output "$OUT" | tee "$OUT/run_log.txt"
python analyze_search.py "$OUT"

for f in comparison.csv hyperparameter_search.csv search_tables.md; do
  if cmp -s "results/$f" "$OUT/$f"; then echo "IDENTICAL: $f"; else echo "DIFFERS:   $f"; fi
done
