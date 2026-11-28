#!/usr/bin/env bash
# Full-length runs of both tasks for several seeds, then a check of every log
# against docs/expected_results.md. Meant for a GPU machine.
#
#   DEVICE=cuda scripts/verify.sh
#   SEEDS="1 2 3" TASKS="arith mnist" MNIST_EPOCHS=20 OUT_DIR=runs/verify scripts/verify.sh
#
# All runs start at once and share the GPU. Arithmetic uses runner.sh's 100 epochs.
# MNIST defaults to 20 epochs instead of run.sh's 100: the README reports that its
# rules separate within a few epochs, and 20 keeps the run to a fraction of the time.
# Set MNIST_EPOCHS=100 for the full schedule.
#
# Note: run_crl.py does not seed from --seed (only torch.manual_seed(0) at import),
# so MNIST seeds differ only in the unseeded Python/NumPy randomness.
set -u

ROOT=$(cd "$(dirname "$0")/.." && pwd)
export DEVICE=${DEVICE:-auto}
SEEDS=${SEEDS:-"1 2 3"}
TASKS=${TASKS:-"arith mnist"}
MNIST_EPOCHS=${MNIST_EPOCHS:-20}
OUT_DIR=${OUT_DIR:-$ROOT/runs/verify-$(date +%Y%m%d-%H%M%S)}
PYTHON=${PYTHON:-python}

mkdir -p "$OUT_DIR"
OUT_DIR=$(cd "$OUT_DIR" && pwd)
echo "device: $DEVICE  seeds: $SEEDS  tasks: $TASKS  outputs: $OUT_DIR"
"$PYTHON" -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

arith() {  # train, then evaluate the best checkpoint
    dir="$OUT_DIR/arith-seed$1"; mkdir -p "$dir"; cd "$dir" || return 1
    sh "$ROOT/synthetic/runner.sh" 3 32 64 "$1" > /dev/null 2> stderr.log
    sh "$ROOT/synthetic/eval_runner.sh" 3 32 64 "$1" > /dev/null 2>> stderr.log
}

mnist() {
    dir="$OUT_DIR/mnist-seed$1"; mkdir -p "$dir"; cd "$dir" || return 1
    EPOCHS=$MNIST_EPOCHS sh "$ROOT/MNIST/run.sh" "$1" > run.log 2>&1
}

start=$(date +%s)
for seed in $SEEDS; do
    for task in $TASKS; do
        ( $task "$seed" ) &
        echo "started $task seed $seed (pid $!)"
    done
done
wait
echo "all runs finished in $(( ($(date +%s) - start) / 60 )) min"

status=0
check() {
    "$PYTHON" "$ROOT/scripts/check_results.py" "$1" "$2" || status=1
    echo
}
{
    for seed in $SEEDS; do
        for task in $TASKS; do
            if [ "$task" = arith ]; then
                run="$OUT_DIR/arith-seed$seed/3-32-64-$seed-False"
                check arith-train "$run/train.log"
                check arith-eval "$run/eval.log"
            else
                check mnist "$OUT_DIR/mnist-seed$seed/run.log"
            fi
        done
    done
    [ $status -eq 0 ] && echo "ALL CHECKS PASSED" || echo "SOME CHECKS FAILED"
    exit $status
} 2>&1 | tee "$OUT_DIR/summary.txt"
exit "${PIPESTATUS[0]}"
