#!/bin/bash
# After the first Inkling build finishes, switch the model to the 512k x 4 card and reload.
# Unattended: waits for the build cycle to end, then does the whole swap and writes inkling-512k.log.
LOG="$HOME/tf-console/inkling-512k.log"
API="http://127.0.0.1:8899"
: > "$LOG"

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
snap() {
  curl -s --max-time 5 "$API/api/state" | python3 -c '
import json, sys
try: d = json.load(sys.stdin)
except Exception: print("unreachable"); raise SystemExit
j = d.get("job") or {}
m = [x for x in d.get("models", []) if x["id"] == "inkling2-mini"]
m = m[0] if m else {}
p = m.get("progress") or {}
print("%s | %s | pct=%s %s | step=%s/%s | el=%ss" % (
    j.get("state"), m.get("status"), p.get("percent"), p.get("label"),
    p.get("stage"), p.get("stages"), j.get("elapsed")))
'
}
poll() {
  local end=$((SECONDS + $1)) st
  while [ $SECONDS -lt $end ]; do
    st=$(snap); say "    $st"
    case "$st" in done*|error*) return 0 ;; esac
    sleep 10
  done
  say "    gave up waiting"; return 1
}

say "waiting for the first build cycle to finish (tensorfold-inkling2 image)..."
for i in $(seq 1 200); do
  grep -q "inkling cycle end" "$HOME/tf-console/inkling-cycle.log" 2>/dev/null && break
  sleep 15
done
say "build cycle ended: $(tail -3 "$HOME/tf-console/inkling-cycle.log" | tr '\n' ' ' | cut -c1-200)"
say "image: $(docker images --format '{{.Repository}}:{{.Tag}}' | grep -i inkling | tr '\n' ' ')"

say "== restart the console so the new code + inkling-long recipe load =="
systemctl --user restart tf-console
sleep 3
say "recipes now: $(curl -s "$API/api/recipes" | python3 -c 'import json,sys;d=json.load(sys.stdin);print([r["id"] for r in d["recipes"]], "default:", d.get("default_recipe"))')"

say "== bind inkling2-mini -> inkling-long (512k x 4) =="
curl -s --max-time 10 -X POST "$API/api/models/inkling2-mini/recipe" -H 'Content-Type: application/json' \
  -d '{"recipe":"inkling-long"}' | head -c 300; echo

say "== reload with the new card (no rebuild now; it ejects the 256k instance first) =="
curl -s --max-time 10 -X POST "$API/api/models/inkling2-mini/load" -H 'Content-Type: application/json' -d '{}'; echo
poll 600

say "== verify =="
say "container: [$(docker ps --format '{{.Names}}|{{.Status}}' | tr '\n' ' ')]"
say "cmd: $(docker inspect -f '{{join .Config.Cmd \" \"}}' inkling2-mini-tf 2>/dev/null | tr -s ' ' | cut -c1-300)"
say "models: $(curl -s --max-time 8 http://127.0.0.1:8888/v1/models | head -c 260)"
say "health: $(curl -s --max-time 8 http://127.0.0.1:8888/health | head -c 320)"

say "== one real chat turn =="
curl -s -N --max-time 300 -X POST "$API/api/chat" -H 'Content-Type: application/json' \
  -d '{"model":"inkling2-mini","prompt":"In one short sentence: what are you, and what is your context window?"}' \
  | tail -3 | tee -a "$LOG"

say "switch end"
