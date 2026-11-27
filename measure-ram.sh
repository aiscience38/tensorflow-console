#!/bin/bash
# Measure what one parallel stream actually costs, point by point.
# Same model, same window, only PARALLEL changes: the delta between two loads IS one stream.
LOG="$HOME/tf-console/ram-per-stream.log"
REPO="$HOME/Inkling-2-Mini-DGX-Spark-TensorFold"
API=http://127.0.0.1:8888
: > "$LOG"

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

sample() {
  local health active batch rss nv
  health=$(curl -s --max-time 6 "$API/health")
  active=$(printf '%s' "$health" | python3 -c 'import json,sys
try: d=json.load(sys.stdin)
except Exception: print("0"); raise SystemExit
print(round(d.get("memory",{}).get("active",0)/1e9,2))')
  batch=$(printf '%s' "$health" | python3 -c 'import json,sys
try: print(json.load(sys.stdin).get("max_batch_size"))
except Exception: print("?")')
  rss=$(docker stats --no-stream --format '{{.MemUsage}}' inkling2-mini-tf 2>/dev/null | cut -d/ -f1 | tr -d ' ')
  nv=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
  echo "$active|$batch|$rss|$nv"
}

run() {   # run <context> <parallel>
  local ctx=$1 par=$2 out state active batch rss nv
  say "=== CONTEXT=$ctx PARALLEL=$par ==="
  ( cd "$REPO" && ./stop.sh >/dev/null 2>&1 )
  sleep 3
  ( cd "$REPO" && CONTEXT=$ctx PARALLEL=$par TF_INKLING2_ATTN_FP8=1 TF_INKLING2_PREFILL_TC=1 \
      KV_DTYPE=fp8 DRAFTS=1 DRAFTER=dflash2 VISION=1 THINKING=1 TENSORFOLD_MEMORY_RESERVE_GIB=9 \
      nohup ./start.sh > "ram-$ctx-$par.out" 2>&1 )
  for i in $(seq 1 60); do
    state=$(curl -s --max-time 3 "$API/health" | python3 -c 'import json,sys
try: d=json.load(sys.stdin)
except Exception: print("down"); raise SystemExit
print("ok" if d.get("status")=="ok" else "warming")' 2>/dev/null)
    [ "$state" = ok ] && break
    sleep 3
  done
  if [ "$state" != ok ]; then
    say "  FAILED: $(grep -iE '^error:|ERROR' "ram-$ctx-$par.out" | tail -1 | cut -c1-200)"
    return
  fi
  out=$(sample); active=$(echo "$out" | cut -d'|' -f1); batch=$(echo "$out" | cut -d'|' -f2)
  rss=$(echo "$out" | cut -d'|' -f3); nv=$(echo "$out" | cut -d'|' -f4)
  say "  RESULT ctx=$ctx par=$par | engine active=${active} GB | max_batch_size=$batch | container RSS=${rss} | nvidia-smi used=${nv} MiB"
}

for pair in "262144 1" "262144 2" "524288 1" "524288 2"; do
  set -- $pair
  run "$1" "$2"
done

say "=== restore the 512k single-stream card ==="
( cd "$REPO" && ./stop.sh >/dev/null 2>&1 ); sleep 3
( cd "$REPO" && CONTEXT=524288 PARALLEL=1 TF_INKLING2_ATTN_FP8=1 TF_INKLING2_PREFILL_TC=1 \
    KV_DTYPE=fp8 DRAFTS=1 DRAFTER=dflash2 VISION=1 THINKING=1 TENSORFOLD_MEMORY_RESERVE_GIB=9 \
    nohup ./start.sh > ram-restore.out 2>&1 )
for i in $(seq 1 60); do
  curl -s --max-time 3 "$API/health" | grep -q '"status": "ok"' && break; sleep 3
done
say "restored: $(sample)"
say "ram measure end"
