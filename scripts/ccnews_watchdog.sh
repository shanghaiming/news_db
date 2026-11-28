#!/usr/bin/env bash
# Kill CC-NEWS worker processes whose log has been silent for STALE_SECS —
# the month run then fails fast and the parallel script moves to the next month;
# the cleanup pass re-runs skipped months (per-file resume makes that cheap).
set -u
cd "$(dirname "$0")/.."
STALE_SECS=${STALE_SECS:-2400}   # must exceed the in-process FILE_DEADLINE (1200s): a slow 1 GB file can log nothing for ~17 min
while true; do
  for pid in $(ps -eo pid,args | grep "[c]cnews-panel" | awk '{print $1}'); do
    log=$(readlink /proc/$pid/fd/1 2>/dev/null)
    if [ -n "$log" ] && [ -f "$log" ]; then
      age=$(( $(date +%s) - $(stat -c %Y "$log") ))
      if [ "$age" -gt "$STALE_SECS" ]; then
        echo "$(date +%H:%M:%S) killing stale worker pid=$pid log=$log age=${age}s"
        kill "$pid"
      fi
    fi
  done
  sleep 120
done
