#!/usr/bin/env bash
# Parallel CC-NEWS backfill: N workers, disjoint months each (round-robin), per-file resume makes
# reruns idempotent (data/runs/ccnews_done.txt). Start: nohup bash scripts/ccnews_parallel.sh 3 &
set -u
cd "$(dirname "$0")/.."
N=${1:-3}
mkdir -p data/runs/logs

months=()
y=2016; m=8
while [ "$y$m" -le "$(date +%Y%m)" ]; do
  months+=("$y $m")
  m=$((m+1)); [ "$m" -gt 12 ] && { m=1; y=$((y+1)); }
done

worker() {
  local id=$1
  local i=0
  for entry in "${months[@]}"; do
    i=$((i+1)); [ $((i % N)) -ne "$id" ] && continue
    y=$(echo $entry | cut -d' ' -f1); mm=$(printf "%02d" $(echo $entry | cut -d' ' -f2))
    last=$(date -d "$y-$mm-01 +1 month -1 day" +%Y-%m-%d)
    echo "=== worker$id ccnews-$y-$mm $(date +%H:%M:%S)"
    nice -n 10 uv run --extra ml news_db backfill --source ccnews-panel --since "$y-$mm-01" --until "$last" \
      > "data/runs/logs/bf-ccnews-$y-$mm.log" 2>&1 || echo "FAILED ccnews-$y-$mm"
  done
  echo "worker$id done $(date)"
}

for id in $(seq 0 $((N-1))); do worker "$id" & done
wait
echo "ALL CC-NEWS DONE $(date)"
