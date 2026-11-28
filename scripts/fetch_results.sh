#!/usr/bin/env bash
# Copy verification results from a remote machine (e.g. a RunPod pod) over SSH.
#
#   scripts/fetch_results.sh root@<pod-ip> <ssh-port>
#   KEY=~/.ssh/id_ed25519 DEST=runs/pod scripts/fetch_results.sh root@203.0.113.7 22116
#
# Use the pod's "SSH over exposed TCP" address (root@<ip> -p <port>). The proxied
# <id>@ssh.runpod.io address only opens interactive shells and can't stream files.
#
# Fetches logs and summaries only: model checkpoints are skipped unless WITH_MODELS=1.
# Safe to run while verify.sh is still going; it then shows progress instead.
set -eu

if [ $# -lt 1 ]; then
    sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
HOST=$1
PORT=${2:-22}
REMOTE_DIR=${REMOTE_DIR:-/workspace/neural_production_systems}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DEST=${DEST:-$ROOT/runs/pod-$(date +%Y%m%d-%H%M%S)}
SSH=${SSH:-ssh}

ssh_opts=(-p "$PORT" -o ServerAliveInterval=30)
[ -n "${KEY:-}" ] && ssh_opts+=(-i "$KEY")

excludes="--exclude=*.pt --exclude=model"
[ "${WITH_MODELS:-0}" = 1 ] && excludes=""

mkdir -p "$DEST"
echo "fetching $HOST:$REMOTE_DIR/{runs,verify.out} -> $DEST"
# shellcheck disable=SC2086  # $excludes is meant to split into separate options
"$SSH" "${ssh_opts[@]}" "$HOST" \
    "cd '$REMOTE_DIR' && tar czf - $excludes \$(ls -d runs verify.out 2>/dev/null)" \
    | tar xzf - -C "$DEST"

summaries=$(find "$DEST/runs" -name summary.txt 2>/dev/null | sort)
if [ -n "$summaries" ]; then
    for s in $summaries; do
        echo "===== $s"
        cat "$s"
    done
else
    echo "no summary.txt yet: verify.sh is still running (or has not been started)"
    for log in "$DEST"/runs/*/mnist-seed*/run.log; do
        [ -f "$log" ] && echo "  $(basename "$(dirname "$log")"): $(grep -c '^Epoch number' "$log") MNIST epochs done"
    done
    for log in "$DEST"/runs/*/arith-seed*/*/train.log; do
        [ -f "$log" ] && echo "  $(basename "$(dirname "$(dirname "$log")")"): last $(grep -o '^epoch:[0-9]*' "$log" | tail -1)"
    done
    [ -f "$DEST/verify.out" ] && { echo "--- tail of verify.out"; tail -5 "$DEST/verify.out"; }
fi
echo "saved to $DEST"
