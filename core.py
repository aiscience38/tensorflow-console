"""Pure logic for tf-console — discovery, registry merge, plans, stats.

No docker, no network, no filesystem writes: everything here is a function of
its arguments so it can be unit-tested on any machine.
"""
from __future__ import annotations

import copy
import json
import os
import re
import time
from pathlib import Path

STATUSES = ("stopped", "starting", "loading", "ready", "stopping", "error")

# Repo directory suffixes that carry no model identity.
_REPO_SUFFIXES = (
    "-single-dgx-spark-tensorfold",
    "-dgx-spark-tensorfold",
    "-tensorfold",
)

_ASSIGN = re.compile(r"^\s*(?:export\s+)?([A-Z_][A-Z0-9_]*)=(.*)$")
_INLINE = re.compile(r"\$\{[A-Z_][A-Z0-9_]*(?::-([^}]*))?\}")
# `: "${MODEL_ID:=nvidia/...}"` — a default set on the way in, which qwen's config uses
_DEFAULT_ASSIGN = re.compile(r'"\$\{([A-Z_][A-Z0-9_]*):=([^}]*)\}"')


def slug(text: str) -> str:
    """Lowercase, dash-separated identifier."""
    s = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
    return re.sub(r"-{2,}", "-", s)


def _clean_value(raw: str) -> str:
    v = raw.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
        v = v[1:-1]
    # ${NAME:-default} anywhere in the value resolves to the default; ${NAME} to nothing.
    v = _INLINE.sub(lambda m: m.group(1) or "", v)
    # bare $NAME has no known value here: drop it rather than show a literal placeholder
    return re.sub(r"\$[A-Z_][A-Z0-9_]*", "", v)


def parse_config_sh(text: str) -> dict[str, str]:
    """Read the `NAME=value` assignments out of a repo's scripts/config.sh.

    Values written as ${NAME:-default} resolve to the default, which is what the
    script would use when the variable is not exported by us.
    """
    out: dict[str, str] = {}
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        m = _ASSIGN.match(line)
        if m:
            out[m.group(1)] = _clean_value(m.group(2))
            continue
        d = _DEFAULT_ASSIGN.search(line)
        if d and d.group(1) not in out:
            out[d.group(1)] = _clean_value(d.group(2))
    return out


def model_id_from_container(container: str) -> str:
    cid = slug(container)
    return cid[:-3] if cid.endswith("-tf") and len(cid) > 3 else cid


def _label_for(cfg: dict, repo_name: str) -> str:
    """SERVED_NAME when it survived parsing, otherwise the repo's model name."""
    for key in ("SERVED_NAME", "MODEL_LABEL"):
        value = (cfg.get(key) or "").strip()
        if value and "$" not in value:
            return value
    return repo_name


def discover_repos(root: Path) -> list[dict]:
    """Every *TensorFold repo under `root` that declares a container name."""
    found: list[dict] = []
    if not root.is_dir():
        return found
    for repo in sorted(p for p in root.iterdir() if p.is_dir()):
        name = repo.name
        if "tensorfold" not in name.lower():
            continue
        cfg_path = repo / "scripts" / "config.sh"
        try:
            cfg = parse_config_sh(cfg_path.read_text())
        except OSError:
            continue
        container = cfg.get("CONTAINER_NAME")
        if not container:
            continue
        model_name = name
        for suffix in _REPO_SUFFIXES:
            if model_name.lower().endswith(suffix):
                model_name = model_name[: -len(suffix)]
                break
        found.append(
            {
                "id": model_id_from_container(container),
                "label": _label_for(cfg, model_name),
                "container": container,
                "port": int(cfg.get("PORT") or 8888),
                "repo": str(repo),
                "image": cfg.get("IMAGE", ""),
                "source": "repo",
                "loadable": (repo / "start.sh").is_file(),
                "model_dir": cfg.get("MODEL_DIR", ""),
                "drafter_dir": cfg.get("DRAFTER_DIR", ""),
                "model_id": cfg.get("MODEL_ID", ""),
                "ablit_id": cfg.get("ABLIT_ID", ""),
                "discovered_from": cfg_path.name,
            }
        )
    return found


_WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".bin", ".pt", ".pth")
_TEXT_ARCH = ("ForCausalLM", "ForConditionalGeneration", "ForSeq2SeqLM", "LMHeadModel")


def classify_asset(entry: Path) -> dict:
    """What is actually in this folder: a chat model, some other asset, or nothing usable?

    The panel is for loading one model and testing chat, so a voice-design repo, a tokenizer
    and an empty HF cache stub are not models — but they were listed as if they were. This
    looks at the files instead of the name: weights present, and a config.json whose
    architecture says it generates text.
    """
    try:
        snapshots = [p for p in sorted((entry / "snapshots").iterdir()) if p.is_dir()] if (entry / "snapshots").is_dir() else []
    except OSError:
        snapshots = []
    root = snapshots[0] if snapshots else entry
    files: list[str] = []
    weights = 0.0
    try:
        for f in root.iterdir():
            try:
                if not f.is_file():
                    continue
                files.append(f.name)
                if f.suffix.lower() in _WEIGHT_SUFFIXES:
                    weights += f.stat().st_size
            except OSError:
                continue
    except OSError:
        pass
    config: dict = {}
    cfg_file = root / "config.json"
    if cfg_file.is_file():
        try:
            config = json.loads(cfg_file.read_text())
        except (OSError, ValueError):
            config = {}
    archs = [str(a) for a in (config.get("architectures") or [])]
    model_type = str(config.get("model_type") or "").lower()
    name = entry.name.lower()
    # "Qwen3TTSForConditionalGeneration" also matches a text architecture, so the
    # non-text hints have to be checked first or a voice model passes as a chat model.
    haystack = " ".join([model_type, name] + [a.lower() for a in archs])
    voice = any(h in haystack for h in ("tts", "voice", "audio", "whisper", "vocoder"))
    other_asset = any(h in haystack for h in ("tokenizer", "embed", "reranker"))
    if not files and weights == 0:
        kind = "empty"
    elif voice:
        kind = "audio"
    elif other_asset:
        kind = "other"
    elif any(h in a for a in archs for h in _TEXT_ARCH):
        kind = "chat"
    elif weights > 0 and config:
        kind = "chat"          # weights plus a config we did not need to parse
    elif weights > 0:
        kind = "chat"          # a bare GGUF/BIN folder is still a model
    else:
        kind = "other"
    return {"kind": kind, "has_weights": weights > 0, "files": len(files), "weights_gb": round(weights / 1e9, 2)}


def _dir_size_gb(path: Path) -> float:
    total = 0
    try:
        for p in path.rglob("*"):
            try:
                if p.is_file() and not p.is_symlink():
                    total += p.stat().st_size
            except OSError:
                continue
    except OSError:
        return 0.0
    return round(total / 1e9, 2)


def discover_assets(model_roots: list[Path], hf_cache: Path, size: bool = True) -> list[dict]:
    """Model directories that exist on disk but have no launcher wired to them.

    These are what 'I keep downloading new things' produces: they show up in the
    panel immediately, flagged unconfigured, until a launcher + recipe exist.
    """
    assets: list[dict] = []
    for root in model_roots:
        if not root.is_dir():
            continue
        for entry in sorted(p for p in root.iterdir() if p.is_dir()):
            assets.append(_asset(entry, f"models/{root.name}", size))
    if hf_cache.is_dir():
        for entry in sorted(p for p in hf_cache.iterdir() if p.is_dir()):
            if not entry.name.startswith("models--"):
                continue
            assets.append(_asset(entry, "hf-cache", size))
    return assets


def _path_tail(value) -> str:
    """A directory as comparable text: $HOME/~ prefixes stripped, trailing slash gone."""
    text = str(value or "").strip().strip('"').strip("'")
    for prefix in ("${HOME}", "$HOME", "~"):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    return text.rstrip("/")


def attach_assets(repos: list[dict], assets: list[dict]) -> list[dict]:
    """Give every launcher the disk directories it already serves; return the rest.

    Without this the panel showed one model many times over: a card for the launcher, a
    second card for the weights folder that launcher's MODEL_DIR points at, a third for its
    DRAFTER_DIR, and — for a repo that mounts the HF cache — a fourth for the checkpoint in
    `models--*`. One model, four rows, three of them not loadable. A folder belongs to a
    launcher when its path ends with that launcher's MODEL_DIR/DRAFTER_DIR, or when it sits in
    the HF cache under the repo id the launcher reads.
    """
    for repo in repos:
        repo["attached"] = []
    loose: list[dict] = []
    for asset in assets:
        path = _path_tail(asset.get("path"))
        owner = None
        for repo in repos:
            for key in ("model_dir", "drafter_dir"):
                tail = _path_tail(repo.get(key))
                if tail and tail != "/" and (path == tail or path.endswith(tail)):
                    owner = repo
                    break
            if owner:
                break
            ids = {str(repo.get(k) or "").strip().lower() for k in ("model_id", "ablit_id")}
            ids.discard("")
            if asset.get("where") == "hf-cache" and str(asset.get("label") or "").strip().lower() in ids:
                owner = repo
                break
        if owner is None:
            loose.append(asset)
        else:
            owner["attached"].append({"path": asset.get("path"), "label": asset.get("label"),
                                      "size_gb": asset.get("size_gb", 0.0)})
    for repo in repos:
        repo["attached_gb"] = round(sum(a.get("size_gb") or 0.0 for a in repo["attached"]), 2)
    return loose


def _asset(entry: Path, where: str, size: bool) -> dict:
    name = entry.name
    if name.startswith("models--"):
        name = name[len("models--"):].replace("--", "/")
    return {
        "id": slug(name),
        "label": name,
        "path": str(entry),
        "where": where,
        "size_gb": _dir_size_gb(entry) if size else 0.0,
        **classify_asset(entry),
        "source": "asset",
        "loadable": False,
    }


def recipe_applies(recipe: dict, model_id: str | None) -> bool:
    """Is this recipe meant for that model? No `applies_to` means it is generic."""
    if not model_id:
        return True
    scope = recipe.get("applies_to")
    if not scope:                      # older recipe files had no scoping
        return True
    if isinstance(scope, str):
        scope = [scope]
    return "*" in scope or model_id in scope


def recipes_for(recipes: dict, model_id: str | None) -> list[dict]:
    """The recipes worth offering on one card."""
    return [r for r in recipes.get("recipes", []) if recipe_applies(r, model_id)]


def default_recipe_id(recipes: dict, model_id: str | None = None) -> str | None:
    """The recipe a model with no choice of its own starts on.

    Reads `default_recipe` from the library, falling back to the single entry
    flagged `default: true`. Returns None when nothing is marked, in which case a
    new model stays unbound instead of silently inheriting an unrelated recipe.
    """
    rid = recipes.get("default_recipe")
    if rid:
        entry = next((r for r in recipes.get("recipes", []) if r.get("id") == rid), {})
        if model_id is None or recipe_applies(entry, model_id):
            return rid
    if model_id:
        # the library default was measured on another model — take the first one that fits this one
        for r in recipes.get("recipes", []):
            if recipe_applies(r, model_id):
                return r.get("id")
    if rid:
        return rid
    for r in recipes.get("recipes", []):
        if r.get("default"):
            return r.get("id")
    return None


def merge_registry(cached: dict, discovered: dict, default_recipe: str | None = None) -> dict:
    """Fold `discovered` into `cached`, keeping every user decision.

    User-owned fields (recipe, label override, hermes_backend, enabled) survive a
    refresh. Entries whose launcher disappeared stay listed but are marked
    missing, so a broken download is visible instead of silently vanishing.

    A model that has never been bound gets `default_recipe`; a model whose recipe
    the user deliberately cleared (recipe_cleared) keeps that clear.
    """
    models = {m["id"]: dict(m) for m in cached.get("models", [])}
    launchers = {m["id"]: m for m in discovered.get("launchers", [])}
    assets = {m["id"]: m for m in discovered.get("assets", [])}
    seen: set[str] = set()

    for mid, live in launchers.items():
        seen.add(mid)
        prev = models.get(mid, {})
        merged = {k: v for k, v in live.items()}
        for key in ("recipe", "recipe_cleared", "hermes_backend", "label_override", "enabled",
                    "notes", "overrides"):
            if key in prev:
                merged[key] = prev[key]
        if prev.get("label_override"):
            merged["label"] = prev["label_override"]
        merged.setdefault("recipe", None)
        merged.setdefault("recipe_cleared", False)
        if not merged["recipe"] and not merged["recipe_cleared"]:
            chosen = default_recipe
            if discovered.get("recipes"):
                chosen = default_recipe_id(discovered["recipes"], mid)
            if chosen:
                merged["recipe"] = chosen
        merged.setdefault("hermes_backend", False)
        merged["missing"] = False
        merged["configured"] = merged.get("recipe") is not None
        models[mid] = merged

    for mid, asset in assets.items():
        if mid in seen:
            continue
        seen.add(mid)
        prev = models.get(mid, {})
        merged = dict(asset)
        for key in ("recipe", "hermes_backend", "label_override", "enabled", "notes", "overrides"):
            if key in prev:
                merged[key] = prev[key]
        if prev.get("label_override"):
            merged["label"] = prev["label_override"]
        merged.setdefault("recipe", None)
        merged.setdefault("hermes_backend", False)
        merged["missing"] = False
        merged["configured"] = merged.get("recipe") is not None
        models[mid] = merged

    owned = {_path_tail(a.get("path")) for m in launchers.values() for a in m.get("attached", [])}
    for mid, prev in list(models.items()):
        if mid not in seen:
            if prev.get("source") == "asset" and _path_tail(prev.get("path")) in owned:
                # the launcher above already lists these files; deleting the row is not deleting the download
                del models[mid]
                continue
            if prev.get("source") == "asset" and not _path_exists(prev.get("path")) \
                    and prev.get("kind") in ("audio", "other", "empty"):
                # the directory is gone and it never held a chat model: a remembered name is not a warning
                del models[mid]
                continue
            prev["missing"] = True
            prev["configured"] = prev.get("recipe") is not None
            models[mid] = prev

    out = {
        "listen_port": cached.get("listen_port", 8899),
        "scanned_at": discovered.get("scanned_at", ""),
        "roots": discovered.get("roots", []),
        "asset_sizes": cached.get("asset_sizes", {}),
        "models": sorted(models.values(), key=lambda m: (not m.get("loadable"), m["id"])),
    }
    return out


def _path_exists(path) -> bool:
    """True if a registry path still exists here. Paths are written with ${HOME}/~ and may point
    inside a container mount, so only asset paths (real host directories) are checked."""
    if not path:
        return False
    raw = str(path)
    for prefix in ("${HOME}", "$HOME", "~"):
        if raw.startswith(prefix):
            raw = os.path.expanduser(raw.replace("${HOME}", "~", 1).replace("$HOME", "~", 1))
            break
    return os.path.exists(raw)


def visible_models(models: list[dict]) -> list[dict]:
    """What the panel is allowed to show: things you can load, and downloaded chat models.

    A voice-design repo, a tokenizer, an embedding or an empty HF cache stub is not a model this
    panel can start and talk to, so it never reaches the page. A chat model whose files are gone
    stays visible — that is a warning worth seeing, not clutter.
    """
    return [m for m in models if m.get("loadable") or m.get("kind") == "chat"]


def parse_meminfo(text: str) -> dict:
    """MemTotal / MemAvailable from /proc/meminfo, in bytes."""
    want = {"MemTotal": 0, "MemAvailable": 0, "MemFree": 0, "Cached": 0}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        key = key.strip()
        if key in want:
            num = rest.strip().split()[0] if rest.strip() else "0"
            try:
                want[key] = int(num) * 1024          # the file is in kB
            except ValueError:
                want[key] = 0
    total = want["MemTotal"]
    available = want["MemAvailable"] or want["MemFree"]
    return {"total": total, "available": available, "free": want["MemFree"], "cached": want["Cached"]}


def parse_nvidia_smi(text: str) -> dict:
    """One CSV line of `nvidia-smi --query-gpu=...`, tolerating [N/A] fields.

    On a GB10 the GPU has no memory of its own — it is one unified pool with the CPU,
    so `memory.total`/`memory.used` come back [N/A] and `unified` is the honest answer.
    """
    line = next((l for l in text.splitlines() if l.strip()), "")
    parts = [p.strip() for p in line.split(",")]
    def num(value):
        try:
            return float(str(value).replace("%", "").split()[0])
        except (ValueError, IndexError):
            return None
    out = {"name": parts[0] if parts and parts[0] else "", "util_pct": None, "temp_c": None,
           "power_w": None, "mem_total": None, "mem_used": None, "mem_util_pct": None}
    if len(parts) >= 6:
        # name, memory.total, memory.used, memory.free, utilization.gpu, temperature.gpu [, power.draw]
        out["mem_total"] = num(parts[1])
        out["mem_used"] = num(parts[2])
        out["util_pct"] = num(parts[4])
        out["temp_c"] = num(parts[5])
    if len(parts) >= 7:
        out["power_w"] = num(parts[6])
    if len(parts) >= 8:
        out["mem_util_pct"] = num(parts[7])
    out["unified"] = out["mem_total"] is None
    return out


def gauges(mem: dict, gpu: dict, health: dict | None = None) -> dict:
    """The numbers for the two bars: system RAM and the GPU."""
    total = mem.get("total") or 0
    used = max(total - (mem.get("available") or 0), 0)
    gpu_mem_total = gpu.get("mem_total")
    gpu_mem_used = gpu.get("mem_used")
    hmem = (health or {}).get("memory") or {}
    live = (health or {}).get("live") or {}
    return {
        "ram": {"total_gb": round(total / 1e9, 1), "used_gb": round(used / 1e9, 1),
                "pct": round(100.0 * used / total, 1) if total else None,
                "cached_gb": round((mem.get("cached") or 0) / 1e9, 1)},
        "gpu": {"name": gpu.get("name") or "", "util_pct": gpu.get("util_pct"),
                "mem_util_pct": gpu.get("mem_util_pct"),
                "busy": bool((gpu.get("util_pct") or 0) > 0 or (live.get("decode_tokens_per_second") or 0) > 0),
                "temp_c": gpu.get("temp_c"), "power_w": gpu.get("power_w"),
                "unified": bool(gpu.get("unified")),
                "pct": (round(100.0 * gpu_mem_used / gpu_mem_total, 1)
                        if gpu_mem_total and gpu_mem_used is not None else None),
                "total_gb": round(gpu_mem_total / 1e9, 1) if gpu_mem_total else None,
                "used_gb": round(gpu_mem_used / 1e9, 1) if gpu_mem_used is not None else None},
        "model": {"resident_gb": round((hmem.get("active") or 0) / 1e9, 1) if hmem else None,
                  "peak_gb": round((hmem.get("peak") or 0) / 1e9, 1) if hmem else None,
                  "connections": live.get("connections"), "tok_per_s": live.get("decode_tokens_per_second")},
        "at": time.strftime("%H:%M:%S"),
    }


def derive_status(entry: dict, running: set[str], health: dict | None, job: dict | None) -> str:
    """One word the UI can paint."""
    if job and job.get("model") == entry["id"] and job.get("state") == "running":
        return "stopping" if job.get("action") == "eject" else "loading"
    if job and job.get("model") == entry["id"] and job.get("state") == "error":
        return "error"
    is_running = entry.get("container") in running
    if is_running and health:
        return "ready"
    if is_running:
        return "starting"
    if entry.get("missing"):
        return "error"
    return "stopped"


def load_plan(models: list[dict], target_id: str, running: set[str]) -> list[dict]:
    """Everything that must happen before `target_id` is serving.

    One model resident at a time: every other running launcher is ejected first, because both
    repos bind port 8888 and the box cannot hold two of them (Qwen needs ~107 GiB before its
    cache, Inkling ~49 GiB at the largest shape, against 121 GiB of unified memory).
    """
    target = next((m for m in models if m["id"] == target_id), None)
    if target is None:
        raise KeyError(target_id)
    if not target.get("loadable"):
        raise ValueError(f"{target_id} has no launcher")
    steps = []
    for m in models:
        if m.get("container") in running and m["id"] != target_id:
            steps.append({"action": "eject", "model": m["id"], "script": "stop.sh"})
    if target.get("container") in running:
        steps.append({"action": "restart", "model": target_id, "script": "start.sh"})
    else:
        steps.append({"action": "load", "model": target_id, "script": "start.sh"})
    return steps


def eject_plan(models: list[dict], target_id: str, running: set[str]) -> list[dict]:
    target = next((m for m in models if m["id"] == target_id), None)
    if target is None:
        raise KeyError(target_id)
    if target.get("container") not in running:
        return []
    return [{"action": "eject", "model": target_id, "script": "stop.sh"}]


def chat_stats(
    ttft_s: float,
    total_s: float,
    tokens: int,
    prompt_tokens: int,
    context_length: int | None,
) -> dict:
    """Timing and context numbers the chat box shows after every turn."""
    tokens = max(int(tokens), 0)
    gen_s = max(float(total_s) - float(ttft_s), 0.0)
    tok_per_s = round(tokens / gen_s, 1) if tokens and gen_s > 0.05 else 0.0
    used = max(int(prompt_tokens), 0) + tokens
    pct = round(100.0 * used / context_length, 1) if context_length else 0.0
    return {
        "ttft_ms": round(float(ttft_s) * 1000),
        "total_ms": round(float(total_s) * 1000),
        "tokens": tokens,
        "tok_per_s": tok_per_s,
        "prompt_tokens": max(int(prompt_tokens), 0),
        "context_used": used,
        "context_length": context_length or 0,
        "context_pct": pct,
    }


CTX_MIN, CTX_MAX = 1024, 524288   # 512k is this model's working window; the engine accepts more but cannot serve it
PAR_MIN, PAR_MAX = 1, 64


def validate_overrides(context=None, parallel=None, temperature=None) -> dict:
    """Normalise a hand-set window / stream count, rejecting what start.sh cannot take.

    Returns only the keys that were supplied, so a caller can set one and leave the other.
    Raises ValueError with a message fit to show in the panel.
    """
    out: dict[str, str] = {}
    if context not in (None, "", "null"):
        try:
            ctx = int(str(context).strip())
        except (TypeError, ValueError):
            raise ValueError("context must be a whole number of tokens")
        if not CTX_MIN <= ctx <= CTX_MAX:
            raise ValueError(f"context must be between {CTX_MIN} and {CTX_MAX} tokens (512k is the ceiling)")
        out["CONTEXT"] = str(ctx)
    if parallel not in (None, "", "null"):
        try:
            par = int(str(parallel).strip())
        except (TypeError, ValueError):
            raise ValueError("parallel must be a whole number of streams")
        if not PAR_MIN <= par <= PAR_MAX:
            raise ValueError(f"parallel must be between {PAR_MIN} and {PAR_MAX} streams")
        out["PARALLEL"] = str(par)
    if temperature not in (None, "", "null"):
        try:
            temp = float(str(temperature).strip())
        except (TypeError, ValueError):
            raise ValueError("temperature must be a number between 0 and 2")
        if not 0.0 <= temp <= 2.0:
            raise ValueError("temperature must be between 0 and 2")
        out["TEMPERATURE"] = f"{temp:g}"
    return out


def effective_recipe(recipe: dict, overrides: dict | None) -> dict:
    """The recipe as it will actually be served: the card's own CONTEXT/PARALLEL on top.

    A stream reserves its whole window at load, so these two numbers are the ones that decide
    whether a card fits on this box. Overriding them must change the load itself, not only the
    label — everything downstream (recipe_env, recipe_args, the shape line) reads this.
    """
    eff = copy.deepcopy(recipe or {})
    serving = eff.setdefault("serving", {})
    for key, value in (overrides or {}).items():
        if key in ("CONTEXT", "PARALLEL", "TEMPERATURE") and value not in (None, ""):
            serving[key] = str(value)
    return eff


def effective_shape(recipe: dict, overrides: dict | None) -> dict:
    """What the card will ask for, as numbers, for the page to show and prefill."""
    serving = effective_recipe(recipe, overrides).get("serving") or {}
    def as_int(value):
        try:
            return int(str(value).strip())
        except (TypeError, ValueError):
            return None
    def as_float(value):
        try:
            return float(str(value).strip())
        except (TypeError, ValueError):
            return None
    return {"context": as_int(serving.get("CONTEXT")), "parallel": as_int(serving.get("PARALLEL")),
            "temperature": as_float(serving.get("TEMPERATURE"))}


def recipe_env(recipe: dict) -> dict[str, str]:
    """Flatten a recipe into the environment start.sh/stop.sh read."""
    env: dict[str, str] = {}
    for key, value in (recipe.get("serving") or {}).items():
        env[key] = str(value)
    for key, value in (recipe.get("env") or {}).items():
        env[key] = str(value)
    return env


def recipe_args(recipe: dict) -> list[str]:
    return [str(a) for a in (recipe.get("args") or [])]


# --- progress ---------------------------------------------------------------

_BUILD_MARKERS = ("docker build", "prepare.sh", "[1/5] setup", "building", "zig ", "compile", "fetching")
# "start.sh" alone is the command echo on every job's first line, so it proves nothing;
# only these show the container is actually being launched.
_START_MARKERS = ("docker run", "tensorfold-native serve", "[3/5] launch", "starting container")
_STOP_MARKERS = ("stop.sh", "stopping", "docker stop")

LOAD_STAGES = 6
EJECT_STAGES = 3


def job_progress(job: dict, container_running: bool, health: dict | None, served: int,
                 peak_percent: int = 0) -> dict:
    """Where a load/eject job has actually got to.

    Every number below is a stage boundary reached because something real happened
    (a script line, a container appearing, /health answering, the model answering),
    not a timer. Stages with no measurable fraction are flagged `indeterminate` so
    the UI can move a stripe instead of pretending to know a percentage.

    `peak_percent` is the highest percentage this job has already reported: a bar
    that goes backwards (5 → 55 → 40 → 5) reads as a broken build, so a running job
    only ever moves forward. The returned `peak` feeds the next call.
    """
    action = job.get("action") or "load"
    state = job.get("state") or "running"
    text = "\n".join(job.get("lines") or []).lower()
    out = {
        "action": action,
        "model": job.get("model"),
        "elapsed": round(float(job.get("elapsed") or 0), 1),
        "failed": False,
        "indeterminate": True,
        "percent": 0,
        "label": "",
        "stage": 1,
        "stages": LOAD_STAGES if action != "eject" else EJECT_STAGES,
    }

    if state == "error":
        out.update(percent=100, label="failed — open the log", failed=True, indeterminate=False)
        return out
    if state == "done":
        label = "stopped" if action == "eject" else "ready"
        out.update(percent=100, label=label, indeterminate=False, stage=out["stages"])
        return out

    if action == "eject":
        if container_running:
            out.update(percent=60, label="stopping the container", stage=2)
        else:
            out.update(percent=95, label="releasing the port", stage=3)
        return _settle(out, peak_percent)

    if action == "reload":
        # The instance that is being replaced keeps answering /health until it is gone, so a
        # reload must not read that as "ready": nothing counts until the log shows a launch.
        started = any(m in text for m in _START_MARKERS)
        if not started:
            out.update(percent=8, label="stopping the current instance", stage=1)
            return _settle(out, peak_percent)

    if health and served:
        out.update(percent=100, label="ready", indeterminate=False, stage=LOAD_STAGES)
    elif health:
        out.update(percent=92, label="serving shortly", stage=6)
    elif container_running:
        out.update(percent=72, label="warming up", stage=5)
    elif any(m in text for m in _BUILD_MARKERS):
        # A first run compiles the engine (~20 min); nothing about that is measurable.
        out.update(percent=40, label="building the image", stage=3)
    elif any(m in text for m in _START_MARKERS):
        out.update(percent=55, label="starting the container", stage=4)
    elif any(m in text for m in _STOP_MARKERS):
        out.update(percent=12, label="ejecting the other model", stage=2)
    else:
        out.update(percent=5, label="starting", stage=1)
    return _settle(out, peak_percent)


def _settle(progress: dict, peak_percent: int) -> dict:
    """Keep a running job's bar moving forward only, and publish the new peak."""
    if progress.get("failed"):
        progress["peak"] = 100
        return progress
    peak = max(int(peak_percent or 0), int(progress.get("percent") or 0))
    progress["percent"] = peak
    progress["peak"] = peak
    return progress


def rate_from_metrics(before: dict | None, after: dict | None) -> dict:
    """Decode rate straight from the engine's counters.

    The stream can arrive in one burst (proxy buffering, a fast 28-token answer), which
    leaves no measurable generation window on the client. The engine already publishes
    generation_tokens_total and request_decode_seconds_sum, so the delta over the turn
    gives the true decode rate. Returns {} when the counters did not move.
    """
    if not before or not after:
        return {}
    d_tokens = float(after.get("generation_tokens", 0)) - float(before.get("generation_tokens", 0))
    d_seconds = float(after.get("decode_seconds", 0)) - float(before.get("decode_seconds", 0))
    if d_tokens <= 0 or d_seconds <= 0.02:
        return {}
    return {"tokens": int(d_tokens), "tok_per_s": round(d_tokens / d_seconds, 1)}


def choose_rate(stream_tok_per_s, engine: dict | None) -> dict:
    """Pick the decode rate to show, and say where it came from.

    The stream is the honest source when tokens actually trickle in. When the answer
    arrives in one burst (proxy buffering, a short reply), client-side timing measures
    the burst, not the decode, and can read absurdly high. The engine's own counter
    delta is authoritative, so it wins whenever it moved — the stream figure is kept
    alongside so the difference is visible rather than hidden.
    """
    stream = round(float(stream_tok_per_s or 0.0), 1)
    rate = stream
    source = "measured on the stream"
    if engine and engine.get("tok_per_s"):
        rate = round(float(engine["tok_per_s"]), 1)
        source = "engine counters"
        if stream and stream > rate * 2:
            source = "engine counters (the answer arrived in one burst)"
    return {"tok_per_s": rate, "speed_source": source, "stream_tok_per_s": stream}
