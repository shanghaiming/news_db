#!/usr/bin/env bash
# Keep the ccnews-hf backfill alive across CDN drops: rerun until STALL_MAX consecutive runs add no shard.
# Start: nohup bash scripts/hf_supervisor.sh [since YYYY-MM-DD] [until YYYY-MM-DD] > data/runs/logs/hf_supervisor-<range>.log 2>&1 &
# Several instances on disjoint year ranges download in parallel (the CDN caps per stream, not per IP).
set -u
cd "$(dirname "$0")/.."
RANGE=""
[ ${#:-1} -ge 2 ] && [ -n "${1:-}" ] && RANGE="--since $1 --until $2"
DONE=data/runs/ccnews_hf_done.txt
STALL_MAX=${STALL_MAX:-8}
stall=0
while [ "$stall" -lt "$STALL_MAX" ]; do
  before=$(wc -l < "$DONE" 2>/dev/null || echo 0)
  echo "=== run start $(date +%H:%M:%S) done=$before"
  nice -n 10 uv run --extra ml news_db backfill --source ccnews-hf $RANGE >> data/runs/logs/bf-ccnews-hf.log 2>&1
  after=$(wc -l < "$DONE" 2>/dev/null || echo 0)
  if [ "$after" -gt "$before" ]; then stall=0; else stall=$((stall+1)); fi
  echo "=== run end $(date +%H:%M:%S) done=$after stall=$stall/$STALL_MAX"
  [ -z "$RANGE" ] && [ "$after" -ge 479 ] && break
  sleep 60
done
echo "SUPERVISOR EXIT done=$(wc -l < "$DONE" 2>/dev/null || echo 0) $(date)"
