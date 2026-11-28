#!/usr/bin/env bash
# Ordered, single-job, memory-guarded backfill of every source, then extraction and features.
# Start:  nohup bash scripts/backfill_all.sh > data/runs/backfill.log 2>&1 &
# Watch:  tail -f data/runs/backfill.log ; free -g ; nvidia-smi
set -u
cd "$(dirname "$0")/.."
mkdir -p data/runs/logs
MIN_RAM_GB=${MIN_RAM_GB:-7}
[ -f .env ] && export $(grep -v '^#' .env | grep -v '^$' | xargs)
# HF model downloads: the local socks:// ALL_PROXY breaks httpx inside huggingface_hub; hf-mirror is direct.
unset ALL_PROXY all_proxy HTTPS_PROXY https_proxy HTTP_PROXY http_proxy
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}

need_ram() {
  while [ "$(awk '/MemAvailable/ {printf "%.0f", $2/1048576}' /proc/meminfo)" -lt "$MIN_RAM_GB" ]; do
    echo "waiting for ${MIN_RAM_GB}GB free RAM ($(date))"; sleep 300
  done
}
step() { local name=$1; shift; need_ram; echo "=== $name $(date)"; nice -n 10 uv run --extra ml --extra gcp news_db "$@" > "data/runs/logs/$name.log" 2>&1 || echo "FAILED $name"; }

# 1. series (small)
for s in fred-fx fred-rates fred-commodities pink-sheet eia comtrade scfi; do step "bf-$s" backfill --source "$s"; done
# 2. coded events (bulk files)
for s in icews gta ucdp-ged vdem dpi reign epu gsdb gdelt1-events acled; do step "bf-$s" backfill --source "$s"; done
step bf-gdelt2 backfill --source gdelt2-agg
# 3. official texts
for s in cn-pboc cn-nbs cn-gacc cn-mof cn-ndrc cn-mofcom cn-mee us-fed us-treasury jp-boj eu-ecb; do step "bf-$s" backfill --source "$s"; done
step norm-1 extract --stage normalize; step rules-1 extract --stage rules
step feat-0 features --freq monthly            # features v0: coded events + series + official (no fine extraction yet)
# 4. narrative panel, pre-2016 via APIs/site archives (slow: NYT ~3 days, People's Daily ~6 days, Guardian 2-3 weeks)
step bf-nyt backfill --source nyt
step norm-2 extract --stage normalize; step rules-2 extract --stage rules
step bf-peoples-daily backfill --source peoples-daily
for s in el-pais zeit japan-times; do step "bf-$s" backfill --source "$s"; done
step norm-3 extract --stage normalize; step rules-3 extract --stage rules
step bf-guardian backfill --source guardian
# 5. CC-NEWS month by month: each month is 130-690 WARC files of ~1 GB (130-690 GB streamed, ~9 MB/s direct
#    => 4-21 h/month; only panel domains are kept on disk). An interrupted month resumes from
#    data/runs/ccnews_done.txt: rerun the same backfill command. Disjoint months may run in parallel processes.
y=2016; m=8
while [ "$y$m" -le "$(date +%Y%m)" ]; do
  last=$(date -d "$y-$m-01 +1 month -1 day" +%Y-%m-%d)
  step "bf-ccnews-$y-$m" backfill --source ccnews-panel --since "$y-$m-01" --until "$last"
  m=$((m+1)); [ "$m" -gt 12 ] && { m=1; y=$((y+1)); }
done
step norm-4 extract --stage normalize; step rules-4 extract --stage rules
# 6. GPU stages (one at a time; each refuses to start with < 3.5 GB free VRAM and < 6 GB free RAM)
step embed extract --stage embed
step coarse extract --stage coarse
# 7. Fine extraction on the GLM Coding Plan via the claude CLI (stops itself when the plan quota is spent; just re-run)
step fine-submit extract --stage fine-submit
step fine-run extract --stage fine-run
echo "fine extraction pass $(date); if 'fine_pending' in 'uv run news_db report' is > 0, re-run 'uv run news_db extract --stage fine-run' after the quota reset, then:"
step feat-1 features --freq monthly; step feat-w features --freq weekly
step validate validate; step report report
echo "DONE $(date)"
