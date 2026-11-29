#!/usr/bin/env bash
# Parallel CC-NEWS backfill: N workers, disjoint months each (round-robin), per-file resume makes
# reruns idempotent (data/runs/ccnews_done.txt). Start: nohup bash scripts/ccnews_parallel.sh 3 &
# Usage: ccnews_parallel.sh N [from_year] [to_year]  — split years across direct/proxy pools
# (CC rate-limits per source IP; the local link and the Clash exit have separate quotas)
set -u
cd "$(dirname "$0")/.."
N=${1:-3}
Y0=${2:-2016}
Y1=${3:-$(date +%Y)}
mkdir -p data/runs/logs

months=()
if [ ${#Y0} -eq 6 ]; then y=${Y0:0:4}; m=$((10#${Y0:4:2})); else y=$Y0; m=8; [ "$Y0" -gt 2016 ] && m=1; fi
while [ "$y$m" -le "$(date +%Y%m)" ] && [ "$y" -le "$Y1" ]; do
  months+=("$y $m")
  m=$((m+1)); [ "$m" -gt 12 ] && { m=1; y=$((y+1)); }
done

worker() {
  local id=$1
  sleep $((id * 20))   # stagger startup so the 6 workers don't race on the DuckDB lock at once
  local i=0
  for entry in "${months[@]}"; do
    i=$((i+1)); [ $((i % N)) -ne "$id" ] && continue
    y=$(echo $entry | cut -d' ' -f1); mm=$(printf "%02d" $(echo $entry | cut -d' ' -f2))
    last=$(date -d "$y-$mm-01 +1 month -1 day" +%Y-%m-%d)
    avail=$(df --output=avail -BG /home | tail -1 | tr -dc 0-9)
    if [ "$avail" -lt 60 ]; then echo "SKIPPED ccnews-$y-$mm (only ${avail}G free)"; continue; fi
    echo "=== worker$id ccnews-$y-$mm $(date +%H:%M:%S)"
    nice -n 10 uv run --extra ml news_db backfill --source ccnews-panel --since "$y-$mm-01" --until "$last" \
      > "data/runs/logs/bf-ccnews-$y-$mm.log" 2>&1 || echo "FAILED ccnews-$y-$mm"
  done
  echo "worker$id done $(date)"
}

for id in $(seq 0 $((N-1))); do worker "$id" & done
wait

# cleanup rounds: a FAILED marker means the month's latest attempt failed (logs are overwritten
# each run); per-file resume makes reruns cheap, so retry up to 3 rounds — this pool's year range only
for round in 1 2 3; do
  mapfile -t failed < <(grep -l "^FAILED ccnews-" data/runs/logs/bf-ccnews-*.log 2>/dev/null | sed 's/.*bf-ccnews-//; s/\.log//' | awk -v a="$Y0" -v b="$Y1" 'substr($0,1,4) >= a && substr($0,1,4) <= b' || true)
  [ ${#failed[@]} -eq 0 ] && break
  echo "=== cleanup round $round: ${failed[*]} $(date +%H:%M:%S)"
  i=0
  for m in "${failed[@]}"; do
    y=${m:0:4}; mm=${m:5:2}
    ( sleep $(( (i % N) * 20 ))
      last=$(date -d "$y-$mm-01 +1 month -1 day" +%Y-%m-%d)
      nice -n 10 uv run --extra ml news_db backfill --source ccnews-panel --since "$y-$mm-01" --until "$last" \
        > "data/runs/logs/bf-ccnews-$y-$mm.log" 2>&1 || echo "FAILED ccnews-$y-$mm" ) &
    i=$((i+1))
  done
  wait
done
echo "ALL CC-NEWS DONE $(date)"
