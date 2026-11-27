#!/bin/bash
# One real load/eject cycle through the console API, proving the job + progress path.
# Ejecting qwen38-flash-next takes Hermes's own backend down, so this script restores it
# by itself and writes everything to last-cycle.log. Runs detached; nothing depends on
# the agent staying alive.
LOG="$HOME/tf-console/last-cycle.log"
API="http://127.0.0.1:8899"
MID="qwen38-flash-next"
: > "$LOG"

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

snapshot() {
  curl -s --max-time 5 "$API/api/state" | python3 -c '
import json,sys
try:
    d = json.load(sys.stdin)
except Exception:
    print("unreachable"); raise SystemExit
j = d.get("job") or {}
m = [x for x in d.get("models", []) if x["id"] == "qwen38-flash-next"]
m = m[0] if m else {}
p = m.get("progress") or {}
print("%s | %s | pct=%s %s | elapsed=%ss" % (
    j.get("state"), m.get("status"), p.get("percent"), p.get("label"), j.get("elapsed")))
'
}

poll() {  # $1 = seconds to wait
  local end=$((SECONDS + $1)) st
  while [ $SECONDS -lt $end ]; do
    st=$(snapshot)
    say "    $st"
    case "$st" in
      done*)  return 0 ;;
      error*) return 1 ;;
    esac
    sleep 2
  done
  say "    timed out"
  return 1
}

say "cycle start — 20s grace so the agent can finish its message before its backend goes away"
sleep 20

say "== eject =="
curl -s --max-time 10 -X POST "$API/api/models/$MID/eject" -H 'Content-Type: application/json' -d '{}'
echo
poll 180 && EJECT_OK=1 || EJECT_OK=0
say "eject ok=$EJECT_OK"
say "docker ps: [$(docker ps --format '{{.Names}}' | tr '\n' ' ')]"
say "port 8888 health: $(curl -s -o /dev/null -w '%{http_code}' --max-time 4 http://127.0.0.1:8888/health) (000 = refused, which is what we want)"

for attempt in 1 2; do
  say "== load attempt $attempt =="
  curl -s --max-time 10 -X POST "$API/api/models/$MID/load" -H 'Content-Type: application/json' -d '{}'
  echo
  poll 420 && { LOAD_OK=1; break; } || LOAD_OK=0
  [ "$LOAD_OK" = 1 ] && break
  say "load failed, waiting 15s before the retry"
  sleep 15
done

say "load ok=$LOAD_OK"
say "docker ps: [$(docker ps --format '{{.Names}}' | tr '\n' ' ')]"
say "served: $(curl -s --max-time 6 http://127.0.0.1:8888/v1/models | head -c 160)"
say "health mem: $(curl -s --max-time 6 http://127.0.0.1:8888/health | head -c 220)"
if [ "$LOAD_OK" != 1 ]; then
  say "!! qwen did not come back. Run this by hand:"
  say "   cd ~/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold && ./start.sh    # then check last-cycle.log"
fi
say "cycle end"
