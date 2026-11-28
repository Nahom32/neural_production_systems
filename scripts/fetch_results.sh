#!/usr/bin/env bash
# Copy verification results from a remote machine (e.g. a RunPod pod) over SSH.
#
#   cp .pod.env.example .pod.env    # once, then fill in the pod's address
#   scripts/fetch_results.sh
#
# Settings come from .pod.env at the repo root (or the file named by POD_ENV):
# POD_HOST, POD_PORT, POD_KEY, REMOTE_DIR, DEST, WITH_MODELS. Arguments override
# it: scripts/fetch_results.sh root@<pod-ip> <ssh-port>
#
# Use the pod's "SSH over exposed TCP" address (root@<ip> -p <port>). The proxied
# <id>@ssh.runpod.io address only opens interactive shells and can't stream files.
#
# Fetches logs and summaries only: model checkpoints are skipped unless WITH_MODELS=1.
# Safe to run while verify.sh is still going; it then shows progress instead.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
POD_ENV=${POD_ENV:-$ROOT/.pod.env}
if [ -f "$POD_ENV" ]; then
    # shellcheck disable=SC1090
    . "$POD_ENV"
fi

HOST=${1:-${POD_HOST:-}}
PORT=${2:-${POD_PORT:-22}}
if [ -z "$HOST" ]; then
    echo "No pod address: set POD_HOST in $POD_ENV (see .pod.env.example) or pass it." >&2
    echo >&2
    sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 2
fi
REMOTE_DIR=${REMOTE_DIR:-/workspace/neural_production_systems}
DEST=${DEST:-$ROOT/runs/pod-$(date +%Y%m%d-%H%M%S)}
SSH=${SSH:-ssh}
KEY=${POD_KEY:-}
case "$KEY" in "~/"*) KEY=$HOME/${KEY#\~/} ;; esac   # ~ isn't expanded inside quotes

ssh_opts=(-p "$PORT" -o ServerAliveInterval=30)
[ -n "$KEY" ] && ssh_opts+=(-i "$KEY")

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
