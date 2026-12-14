#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1

if [ "$#" -eq 0 ]; then
  echo "usage: scripts/run_experiments.sh <configs...> [-- <hfo.train options, default --cv>]"
  exit 1
fi

if [ -z "${HFO_QUEUE:-}" ]; then
  mkdir -p runs
  log="runs/queue_$(date +%Y%m%d-%H%M%S).log"
  HFO_QUEUE=1 nohup "$0" "$@" > "$log" 2>&1 &
  echo "queue started (pid $!), log: $log"
  exit 0
fi

configs=()
while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do
  configs+=("$1")
  shift
done
[ "$#" -gt 0 ] && shift
[ "$#" -eq 0 ] && set -- --cv

start=$(date +%s)
i=0
for config in "${configs[@]}"; do
  i=$((i + 1))
  echo "[$(date '+%F %T')] ${i}/${#configs[@]} start ${config}"
  "${PYTHON:-python}" -m hfo.train --config "$config" "$@" || echo "[$(date '+%F %T')] FAILED ${config}"
done
echo "[$(date '+%F %T')] queue done in $((($(date +%s) - start) / 60)) min"
echo "next: python -m hfo.aggregate runs/, log the GPU hours in docs/cluster.md, release the environment"
