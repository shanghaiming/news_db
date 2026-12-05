#!/usr/bin/env bash
# Keep the CC-NEWS tail (2024-07 → now) filling unattended: rerun the 6-worker pool over and over; each
# round that leaves failed months (usually a 503-drained rate bucket) switches to the other route
# (Clash exit vs direct IP — separate quotas), until every month's last attempt succeeded.
# Start: nohup bash scripts/cc_supervisor.sh > data/runs/logs/cc_supervisor.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
FROM=${1:-202407}; TO=${2:-202611}
for round in $(seq 1 400); do
  if [ $((round % 2)) -eq 1 ]; then export NEWS_DB_DIRECT_HOSTS=""; route=proxy; else export NEWS_DB_DIRECT_HOSTS=data.commoncrawl.org; route=direct; fi
  echo "=== round $round via $route $(date)"
  bash scripts/ccnews_parallel.sh 6 "$FROM" "$TO" >> data/runs/logs/ccnews_pool.log 2>&1
  left=$(grep -l "'status': 'failed'" data/runs/logs/bf-ccnews-20[2-9][0-9]-*.log 2>/dev/null | awk -F'bf-ccnews-' '{print $2}' | awk -v a="$FROM" -v b="$TO" '{y=substr($0,1,4) substr($0,6,2); if (y>=a && y<=b) print}' | wc -l)
  echo "=== round $round end $(date): $left months still failing"
  [ "$left" -eq 0 ] && { echo "CC TAIL DONE $(date)"; exit 0; }
  sleep 600
done
echo "CC SUPERVISOR GAVE UP $(date)"
