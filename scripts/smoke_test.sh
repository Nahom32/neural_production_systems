#!/usr/bin/env bash
# Short end-to-end run of both tasks: arithmetic training (1 epoch) and evaluation,
# then MNIST training (1 epoch). It checks that every stage runs to completion, not
# the results, which need full-length runs (see scripts/verify.sh).
#
#   DEVICE=cuda scripts/smoke_test.sh        # auto | cuda | mps | cpu
#
# Outputs go to a temporary directory (or OUT_DIR), never into the repo.
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT_DIR=${OUT_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/nps-smoke.XXXXXX")}
export DEVICE=${DEVICE:-auto}
mkdir -p "$OUT_DIR/synthetic" "$OUT_DIR/MNIST"
echo "device: $DEVICE   outputs: $OUT_DIR"

fail() { echo "FAIL: $1 (see $2)"; exit 1; }

run_dir=3-32-64-3-False   # the directory runner.sh names for these arguments

start=$(date +%s)
# main.py trains for EPOCHS - 1 epochs.
(cd "$OUT_DIR/synthetic" && EPOCHS=2 sh "$ROOT/synthetic/runner.sh" 3 32 64 3 > /dev/null 2> stderr.log)
grep -q '^best_eval_mse:' "$OUT_DIR/synthetic/$run_dir/train.log" \
    || fail "arithmetic training" "$OUT_DIR/synthetic/stderr.log"
echo "arithmetic training: ok ($(( $(date +%s) - start ))s)"

# eval.py loads model_best.pt, which is only written once eval MSE drops below 10.
# One epoch is not always enough, so evaluate the latest weights instead.
(cd "$OUT_DIR/synthetic/$run_dir" && [ -f model_best.pt ] || cp model_latest.pt model_best.pt)
start=$(date +%s)
(cd "$OUT_DIR/synthetic" && sh "$ROOT/synthetic/eval_runner.sh" 3 32 64 3 > /dev/null 2>> stderr.log)
grep -q 'FINAL RESULTS' "$OUT_DIR/synthetic/$run_dir/eval.log" \
    || fail "arithmetic evaluation" "$OUT_DIR/synthetic/stderr.log"
echo "arithmetic evaluation: ok ($(( $(date +%s) - start ))s)"

start=$(date +%s)
(cd "$OUT_DIR/MNIST" && EPOCHS=1 sh "$ROOT/MNIST/run.sh" 0 > run.log 2>&1) \
    || fail "MNIST training" "$OUT_DIR/MNIST/run.log"
grep -q '^Epoch number 1$' "$OUT_DIR/MNIST/run.log" || fail "MNIST training" "$OUT_DIR/MNIST/run.log"
echo "MNIST training: ok ($(( $(date +%s) - start ))s)"

echo "smoke test passed"
