#!/usr/bin/env bash
# normalize -> rules -> embed with resource gates for a shared machine: every step waits for free RAM
# (and free VRAM with no other GPU job for the GPU step), runs niced, and retries when interrupted.
# Start: NEWS_DB_DUCK_MEMORY=2GB NEWS_DB_DUCK_THREADS=2 nohup bash scripts/extract_chain.sh > data/runs/logs/extract_chain.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
MIN_RAM=${MIN_RAM:-8}
MIN_VRAM=${MIN_VRAM:-3500}

wait_res() {
  while true; do
    ram=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo)
    if [ "$ram" -lt "$MIN_RAM" ]; then echo "$(date +%m-%d\ %H:%M:%S) waiting: only ${ram}G RAM free"; sleep 300; continue; fi
    if [ "$1" = gpu ]; then
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
      busy=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1 > 500' | wc -l)
      if [ "$free" -lt "$MIN_VRAM" ] || [ "$busy" -gt 0 ]; then
        echo "$(date +%m-%d\ %H:%M:%S) waiting: ${free} MiB VRAM free, $busy other GPU job(s)"; sleep 300; continue
      fi
    fi
    return 0
  done
}

# memory guard: pause the running step (SIGSTOP) while the machine is short of RAM, resume when it recovers —
# a shared box with 31 GB of swap nearly full makes the desktop unusable long before the OOM killer fires
monitor() {
  paused=0
  while true; do
    avail=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo)
    if [ "$avail" -lt 3 ] && [ "$paused" -eq 0 ]; then
      pkill -STOP -f "[n]ews_db extract --stage" && paused=1 && echo "$(date +%m-%d\ %H:%M:%S) PAUSED step: only ${avail}G RAM free"
    elif [ "$paused" -eq 1 ] && [ "$avail" -ge 6 ]; then
      pkill -CONT -f "[n]ews_db extract --stage"; paused=0; echo "$(date +%m-%d\ %H:%M:%S) resumed step (${avail}G RAM free)"
    fi
    sleep 15
  done
}
monitor & MONITOR=$!

step() {
  local label=$1 gate=$2; shift 2
  for attempt in $(seq 1 30); do
    wait_res "$gate"
    echo "$(date +%m-%d\ %H:%M:%S) $label attempt $attempt"
    if nice -n 10 uv run --extra ml news_db "$@" >> "data/runs/logs/$label.log" 2>&1; then
      echo "$(date +%m-%d\ %H:%M:%S) $label ok: $(tail -1 data/runs/logs/$label.log | cut -c1-120)"; return 0
    fi
    echo "$(date +%m-%d\ %H:%M:%S) $label failed: $(grep -E 'Error|error' data/runs/logs/$label.log | tail -1 | cut -c1-140)"
    sleep 120
  done
  echo "GAVE UP on $label"; return 1
}

step normalize cpu extract --stage normalize || { kill "$MONITOR" 2>/dev/null; exit 1; }
step rules cpu extract --stage rules || { kill "$MONITOR" 2>/dev/null; exit 1; }
step embed gpu extract --stage embed || { kill "$MONITOR" 2>/dev/null; exit 1; }
kill "$MONITOR" 2>/dev/null
echo "CHAIN DONE $(date)"
