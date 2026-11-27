#!/usr/bin/env python3
"""Bring one TensorFold model up at boot, exactly as the panel has it configured.

The card's recipe plus its hand-set CONTEXT/PARALLEL (the panel's ctx / streams boxes) are
read from the console's own state, so whatever is loaded at boot is what the panel shows —
no second copy of the numbers to drift out of sync. Which model this starts is the constant
below; everything else comes from the registry.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

MODEL_ID = "inkling2-mini"
ROOT = Path(__file__).resolve().parent
LOG = ROOT / "boot-start.log"


def say(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a") as fh:
        fh.write(line + "\n")


def main() -> int:
    sys.path.insert(0, str(ROOT))
    import core  # the console's own logic: same recipe resolution, same overrides

    registry = json.loads((ROOT / "models.json").read_text())   # the console persists its registry here
    recipes = json.loads((ROOT / "recipes.json").read_text())
    model = next((m for m in registry.get("models", []) if m["id"] == MODEL_ID), None)
    if model is None:
        say(f"no {MODEL_ID} in the registry — nothing to start")
        return 1
    say(f"registry: {ROOT / 'models.json'} · model dir {model.get('repo')}")

    recipe_id = model.get("recipe") or core.default_recipe_id(recipes)
    recipe = next((r for r in recipes.get("recipes", []) if r.get("id") == recipe_id), {})
    effective = core.effective_recipe(recipe, model.get("overrides"))
    shape = core.effective_shape(recipe, model.get("overrides"))
    say(f"card: {recipe_id or '(none)'} · {shape['context']} ctx · {shape['parallel']} streams"
        f" (overrides: {model.get('overrides') or 'none'})")

    port = int(model.get("port") or 8888)
    if _serving(port):
        say(f"something is already serving on :{port} — leaving it alone")
        return 0

    # at boot a user unit can run before dockerd is listening
    for _ in range(90):
        if subprocess.run(["docker", "info"], capture_output=True).returncode == 0:
            break
        time.sleep(2)
    else:
        say("docker did not come up")
        return 1

    repo = Path(model["repo"])
    env = dict(os.environ)
    env.update(core.recipe_env(effective))
    say(f"starting {repo}")
    proc = subprocess.Popen(["./start.sh", *core.recipe_args(effective)], cwd=repo, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:            # stream the build/load into the log, unbuffered
        sys.stdout.write(line)
        sys.stdout.flush()
        with LOG.open("a") as fh:
            fh.write(line)
    code = proc.wait()
    say(f"start.sh exited {code}")
    if code == 0 and _serving(port):
        say(f"{MODEL_ID} is serving on :{port}")
        return 0
    return code or 1


def _serving(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            return json.loads(r.read().decode()).get("status") == "ok"
    except Exception:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
