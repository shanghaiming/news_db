#!/usr/bin/env bash
# Run the GPU chain unattended on a shared card: wait for free VRAM, run coarse (resumable per 200
# articles), retry after OOM interruptions, then chain fine -> features -> validate -> report.
# Start: nohup bash scripts/gpu_supervisor.sh > data/runs/logs/gpu_supervisor.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
MIN_VRAM=${MIN_VRAM:-3900}
for attempt in $(seq 1 400); do   # 400 x (180s + check) ≈ 20h: waits for other users' RAM/GPU jobs to finish
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  # never compete with someone else's GPU job (e.g. a training run): wait while any other process holds >500 MiB
  busy=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '$1 > 500' | wc -l)
  if [ "$free" -lt "$MIN_VRAM" ] || [ "$busy" -gt 0 ]; then
    echo "$(date +%H:%M:%S) waiting: only ${free} MiB VRAM free"; sleep 600; continue
  fi
  echo "$(date +%H:%M:%S) coarse attempt $attempt (${free} MiB VRAM free)"
  if nice -n 10 uv run --extra ml news_db extract --stage coarse >> data/runs/logs/coarse.log 2>&1; then
    echo "$(date +%H:%M:%S) coarse done"
    step() { echo "$(date +%H:%M:%S) $1"; nice -n 10 uv run --extra ml news_db "${@:2}" >> "data/runs/logs/$1.log" 2>&1 || echo "FAILED $1"; }
    step fine-submit extract --stage fine-submit
    step fine-run extract --stage fine-run
    step feat-1 features --freq monthly
    step feat-w features --freq weekly
    step validate validate
    step report report
    echo "GPU CHAIN DONE $(date)"; exit 0
  fi
  sleep 180
done
echo "GPU CHAIN GAVE UP after 400 attempts $(date)"
