#!/bin/bash
# Offload qwen38, then load Inkling-2-Mini on the Mia repo recipe (256k window, 8 streams),
# build included. Detached: the box can sit here for 40 minutes without the agent.
# Leaves Inkling serving on :8888 when it succeeds.
LOG="$HOME/tf-console/inkling-cycle.log"
API="http://127.0.0.1:8899"
: > "$LOG"

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

snap() {
  curl -s --max-time 5 "$API/api/state" | python3 -c '
import json, sys
try:
    d = json.load(sys.stdin)
except Exception:
    print("unreachable"); raise SystemExit
j = d.get("job") or {}
m = [x for x in d.get("models", []) if x["id"] == "inkling2-mini"]
m = m[0] if m else {}
p = m.get("progress") or {}
print("%s | %s | pct=%s %s | step=%s/%s | el=%ss" % (
    j.get("state"), m.get("status"), p.get("percent"), p.get("label"),
    p.get("stage"), p.get("stages"), j.get("elapsed")))
'
}

poll() {  # $1 seconds
  local end=$((SECONDS + $1)) st
  while [ $SECONDS -lt $end ]; do
    st=$(snap); say "    $st"
    case "$st" in done*|error*) return 0 ;; esac
    sleep 10
  done
  say "    gave up waiting"; return 1
}

say "inkling cycle start — 20s grace so the agent can finish its message"
sleep 20

say "== 1. offload qwen =="
curl -s --max-time 10 -X POST "$API/api/models/qwen38-flash-next/eject" -H 'Content-Type: application/json' -d '{}'; echo
poll 240
say "containers now: [$(docker ps --format '{{.Names}}' | tr '\n' ' ')]"
say "port 8888: $(curl -s -o /dev/null -w '%{http_code}' --max-time 4 http://127.0.0.1:8888/health) (000 = refused)"
say "MemAvailable: $(awk '/MemAvailable/{printf "%.0f GiB", $2/1048576}' /proc/meminfo)"

say "== 2. load inkling (first run builds tensorfold-inkling2) =="
curl -s --max-time 10 -X POST "$API/api/models/inkling2-mini/load" -H 'Content-Type: application/json' -d '{}'; echo
poll 2400

say "== 3. verify =="
say "docker: [$(docker ps --format '{{.Names}}|{{.Status}}' | tr '\n' ' ')]"
say "cmd: $(docker inspect -f '{{join .Config.Cmd \" \"}}' inkling2-mini-tf 2>/dev/null | tr -s ' ' | cut -c1-260)"
say "models: $(curl -s --max-time 8 http://127.0.0.1:8888/v1/models | head -c 240)"
say "health: $(curl -s --max-time 8 http://127.0.0.1:8888/health | head -c 300)"

say "== 4. one real chat turn =="
curl -s -N --max-time 240 -X POST "$API/api/chat" -H 'Content-Type: application/json' \
  -d '{"model":"inkling2-mini","prompt":"In one short sentence: what are you?"}' \
  | tail -4 | tee -a "$LOG"

if [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 4 http://127.0.0.1:8888/health)" = "200" ]; then
  say "SUCCESS: Inkling is serving on :8888 and left running"
else
  say "!! Inkling did not come up — qwen is NOT running either. Recover with the panel (Load qwen) or:"
  say "   cd ~/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold && ./start.sh"
fi
say "inkling cycle end"
