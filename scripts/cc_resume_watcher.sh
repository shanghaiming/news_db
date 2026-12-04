#!/usr/bin/env bash
# Relaunch the CC-NEWS tail pools once the HF shard download has drained (they share the home link).
set -u
cd "$(dirname "$0")/.."
while ps -eo args | grep -q "[h]f_supervisor"; do sleep 600; done
echo "$(date) hf supervisors gone; done=$(wc -l < data/runs/ccnews_hf_done.txt)"
if ps -eo args | grep -q "[b]ackfill --source ccnews-hf"; then echo "hf backfill still running; not resuming CC"; exit 0; fi
nohup env NEWS_DB_DIRECT_HOSTS=data.commoncrawl.org bash scripts/ccnews_parallel.sh 4 202407 202506 >> data/runs/logs/ccnews_direct_pool.log 2>&1 &
nohup env NEWS_DB_DIRECT_HOSTS= bash scripts/ccnews_parallel.sh 6 202507 202611 >> data/runs/logs/ccnews_proxy_pool.log 2>&1 &
echo "$(date) CC pools relaunched"
