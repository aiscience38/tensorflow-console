"""Everything that talks to the outside world: docker, the model repos, the API.

Kept apart from core.py so the decisions stay testable without a GPU.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

import core

DOCKER = "docker"
SCRIPT_TIMEOUT = 1800


def _sh(cmd: list[str], cwd: str | None = None, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def running_containers() -> set[str]:
    try:
        p = _sh([DOCKER, "ps", "--format", "{{.Names}}"])
    except (OSError, subprocess.SubprocessError):
        return set()
    if p.returncode != 0:
        return set()
    return {line.strip() for line in p.stdout.splitlines() if line.strip()}


def get_json(url: str, timeout: float = 4.0) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError):
        return None


def get_text(url: str, timeout: float = 4.0) -> str | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read().decode("utf-8", "replace")
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError):
        return None


_METRIC_LINE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(\{[^}]*\})?\s+([0-9.eE+-]+)$")


def metrics_snapshot(port: int) -> dict | None:
    """generation_tokens_total and request_decode_seconds_sum, summed over series."""
    raw = get_text(f"http://127.0.0.1:{port}/metrics")
    if not raw:
        return None
    totals = {"generation_tokens": 0.0, "decode_seconds": 0.0}
    found = False
    for line in raw.splitlines():
        m = _METRIC_LINE.match(line.strip())
        if not m:
            continue
        name, value = m.group(1), float(m.group(3))
        if name.endswith("generation_tokens_total") and name.startswith("tensorfold"):
            totals["generation_tokens"] += value
            found = True
        elif name.endswith("request_decode_seconds_sum") and name.startswith("tensorfold"):
            totals["decode_seconds"] += value
            found = True
    return totals if found else None


def health(port: int) -> dict | None:
    return get_json(f"http://127.0.0.1:{port}/health")


MODEL_PORT = 8888


def _run(cmd: list[str], timeout: float = 6.0) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return out.stdout or ""
    except (OSError, subprocess.SubprocessError):
        return ""


def system_gauges(port: int) -> dict:
    """RAM and GPU right now, plus what the resident model is holding."""
    try:
        meminfo = Path("/proc/meminfo").read_text()
    except OSError:
        meminfo = ""
    smi = _run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free,"
                "utilization.gpu,temperature.gpu,power.draw,utilization.memory", "--format=csv,noheader"])
    mem = core.parse_meminfo(meminfo)
    gpu = core.parse_nvidia_smi(smi)
    return core.gauges(mem, gpu, health(port))


def served_models(port: int) -> list[dict]:
    payload = get_json(f"http://127.0.0.1:{port}/v1/models") or {}
    return payload.get("data") or []


def context_length(port: int, model_name: str | None = None) -> int | None:
    for entry in served_models(port):
        if model_name and entry.get("id") != model_name:
            continue
        return int(entry.get("context_length") or entry.get("max_model_len") or 0) or None
    return None


class Job:
    """One long-running script (start.sh / stop.sh) with a live log."""

    def __init__(self, action: str, model: str):
        self.id = f"{int(time.time() * 1000)}"
        self.action = action
        self.model = model
        self.state = "running"
        self.started_at = time.time()
        self.ended_at: float | None = None
        self.exit_code: int | None = None
        self.lines: deque[str] = deque(maxlen=4000)
        self.peak = 0          # highest progress the bar has reached for this job
        self._lock = threading.Lock()

    def log(self, line: str) -> None:
        with self._lock:
            self.lines.append(line.rstrip("\n"))

    @property
    def elapsed(self) -> float:
        end = self.ended_at or time.time()
        return round(end - self.started_at, 1)

    def as_dict(self, tail: int = 200) -> dict:
        with self._lock:
            lines = list(self.lines)[-tail:] if tail > 0 else []
        return {
            "id": self.id,
            "action": self.action,
            "model": self.model,
            "state": self.state,
            "elapsed": self.elapsed,
            "exit_code": self.exit_code,
            "lines": lines,
        }


class Runtime:
    """Docker + repo scripts + the serve API, for the local machine."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def run_script(self, model: dict, script: str, env_extra: dict, job: Job, args: list[str] | None = None) -> int:
        repo = Path(model["repo"])
        path = repo / script
        if not path.is_file():
            job.log(f"missing {path}")
            return 127
        env = dict(os.environ)
        env.update({k: str(v) for k, v in env_extra.items()})
        env.setdefault("PREPARE", "auto")
        argv = ["bash", script] + list(args or [])
        job.log(f"$ {' '.join(argv)} in {repo}")
        if env_extra:
            safe = " ".join(f"{k}={v}" for k, v in sorted(env_extra.items()) if not k.startswith("TENSORFOLD_API_KEY"))
            job.log("env " + safe)
        proc = subprocess.Popen(
            argv,
            cwd=str(repo),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        deadline = time.time() + SCRIPT_TIMEOUT
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                job.log(line)
                if time.time() > deadline:
                    job.log(f"timeout after {SCRIPT_TIMEOUT}s — killing")
                    proc.kill()
                    break
            return proc.wait(timeout=60)
        except Exception as exc:  # noqa: BLE001 - the log is the error surface
            job.log(f"script failed: {exc}")
            try:
                proc.kill()
            except OSError:
                pass
            return 1

    def chat_stream(
        self,
        port: int,
        model_name: str,
        messages: list[dict],
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ):
        """Yield ('delta', text) while generating, then ('stats', dict) once.

        Timing is measured here, not inferred from the API: t0 immediately before
        the request, first non-empty delta = TTFT, stream close = total.
        """
        body = {
            "model": model_name,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": True,
        }
        payload = dict(body, stream_options={"include_usage": True})
        before_metrics = metrics_snapshot(port)
        t0 = time.time()
        resp = self._open_stream(port, payload)
        if resp is None:
            resp = self._open_stream(port, body)
        if resp is None:
            yield ("error", "the model did not accept the chat request")
            return

        ttft = None
        text_parts: list[str] = []
        think_parts: list[str] = []
        tokens = 0
        prompt_tokens = 0
        usage_seen = False
        try:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                if chunk.get("usage"):
                    usage = chunk["usage"]
                    usage_seen = True
                    tokens = int(usage.get("completion_tokens") or tokens)
                    prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if ttft is None and (delta.get("content") or delta.get("reasoning_content")):
                        ttft = time.time() - t0      # first byte of anything is the first byte
                    piece = delta.get("content") or ""
                    thinking = delta.get("reasoning_content") or ""
                    if thinking:
                        think_parts.append(thinking)
                    if not piece:
                        continue
                    text_parts.append(piece)
                    tokens += 1
                    yield ("delta", piece)
        finally:
            try:
                resp.close()
            except Exception:  # noqa: BLE001
                pass

        total = time.time() - t0
        text = "".join(text_parts)
        thinking_only = False
        if not text.strip() and "".join(think_parts).strip():
            # A thinking model that used the whole reply budget thinking: show the thinking
            # rather than an empty bubble, and say so instead of pretending it answered.
            text = "".join(think_parts)
            thinking_only = True
        if not usage_seen:
            prompt_tokens = estimate_tokens("".join(m.get("content", "") for m in messages))
            tokens = max(len(text_parts), estimate_tokens(text))
        stats = core.chat_stats(
            ttft if ttft is not None else total,
            total,
            tokens,
            prompt_tokens,
            context_length(port, model_name),
        )
        stats["estimated"] = not usage_seen
        stats["text"] = text
        stats["thinking_only"] = thinking_only
        engine = core.rate_from_metrics(before_metrics, metrics_snapshot(port))
        stats.update(core.choose_rate(stats.get("tok_per_s"), engine))
        if engine:
            if not usage_seen:
                stats["tokens"] = engine["tokens"]
                stats["context_used"] = stats["prompt_tokens"] + engine["tokens"]
                if stats["context_length"]:
                    stats["context_pct"] = round(100.0 * stats["context_used"] / stats["context_length"], 1)
        yield ("stats", stats)

    def _open_stream(self, port: int, payload: dict):
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        try:
            return urllib.request.urlopen(req, timeout=900)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError):
            return None


def estimate_tokens(text: str) -> int:
    """Rough fallback when the server reports no usage: ~4 chars per token."""
    return max(int(len(text) / 4), 0)


class Console:
    """State of the panel: registry, recipes, the one running job."""

    def __init__(self, root: Path, home: Path):
        self.root = Path(root)
        self.home = Path(home)
        self.runtime = Runtime(self.home)
        # Re-entrant: every mutating call refreshes first (which takes the lock) and
        # then writes, so the same thread must be able to take it twice.
        self.lock = threading.RLock()
        self.job: Job | None = None
        self.registry = self._load_registry()
        self.recipes = self._load_recipes()
        self.scanned_at = 0.0
        self._gauges: dict | None = None
        self._gauges_at = 0.0

    # ---- files -------------------------------------------------------
    def _load_json(self, path: Path, default):
        # A registry written by two requests at once can be caught mid-replace, so one
        # bad read is retried before the state is thrown away: losing models.json means
        # every card disappears and the API answers "unknown model" for a live model.
        for attempt in (0, 1):
            try:
                return json.loads(path.read_text())
            except (OSError, ValueError):
                if attempt == 0:
                    time.sleep(0.05)
        return default

    def _load_registry(self) -> dict:
        reg = self._load_json(self.root / "models.json", {})
        reg.setdefault("listen_port", int(os.environ.get("TF_CONSOLE_PORT", "8899")))
        reg.setdefault("models", [])
        return reg

    def _load_recipes(self) -> dict:
        data = self._load_json(self.root / "recipes.json", {"recipes": []})
        data.setdefault("recipes", [])
        return data

    def save_registry(self) -> None:
        """Replace models.json atomically, from a temp file private to this write.

        A single shared `models.json.tmp` lets two threads interleave: one writes half a
        document, the other renames it into place, and the registry is corrupt. The temp
        name carries pid + thread id so concurrent writers cannot see each other's bytes.
        """
        tmp = self.root / f"models.json.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(self.registry, indent=2))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.root / "models.json")
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass


    def recipe_for(self, name: str | None) -> dict:
        if not name:
            return {}
        for r in self.recipes.get("recipes", []):
            if r.get("id") == name:
                return r
        return {}

    # ---- discovery ---------------------------------------------------
    def refresh(self, force: bool = False) -> dict:
        with self.lock:
            if not force and (time.time() - self.scanned_at) < 30:
                return self.registry
            return self._refresh_locked()

    def _refresh_locked(self) -> dict:
        models_root = self.home / "models"
        hf = self.home / ".cache" / "huggingface" / "hub"
        model_roots = sorted(p for p in models_root.iterdir() if p.is_dir()) if models_root.is_dir() else []
        roots = [models_root, hf]
        launchers = core.discover_repos(self.home)
        assets = core.discover_assets(model_roots, hf, size=False)
        # a launcher's own weights/drafter are not separate models
        assets = core.attach_assets(launchers, assets)
        # size a folded folder once, then remember it — these are multi-GB trees
        sizes = self.registry.get("asset_sizes") or {}
        for repo in launchers:
            for att in repo.get("attached", []):
                p = att.get("path")
                if not p:
                    continue
                if p not in sizes or not sizes[p]:
                    try:
                        sizes[p] = round(core._dir_size_gb(__import__("pathlib").Path(p)), 2)
                    except OSError:
                        sizes[p] = 0.0
                att["size_gb"] = sizes[p]
            repo["attached_gb"] = round(sum(a.get("size_gb") or 0.0 for a in repo.get("attached", [])), 2)
        discovered = {
            "scanned_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "roots": [str(p) for p in roots],
            "launchers": launchers,
            "assets": assets,
            "recipes": self.recipes,
        }
        merged = core.merge_registry(self.registry, discovered,
                                     default_recipe=core.default_recipe_id(self.recipes))
        before = {m["id"] for m in self.registry.get("models", [])}
        after = {m["id"] for m in merged["models"]}
        merged["last_diff"] = {"added": sorted(after - before), "removed": sorted(before - after)}
        merged["asset_sizes"] = sizes
        self.registry = merged
        self.scanned_at = time.time()
        self.save_registry()
        return merged

    def set_recipe(self, model_id: str, recipe_id: str | None) -> dict:
        with self.lock:
            self.refresh()
            for m in self.registry["models"]:
                if m["id"] == model_id:
                    m["recipe"] = recipe_id
                    m["configured"] = recipe_id is not None
                    # Remember a deliberate clear so the next refresh does not hand the
                    # default recipe back to a model the user emptied on purpose.
                    m["recipe_cleared"] = recipe_id is None
                    self.save_registry()
                    return m
            raise KeyError(model_id)

    # ---- state -------------------------------------------------------
    def state(self) -> dict:
        self.refresh()
        running = running_containers()
        models = self.registry.get("models", [])
        healths: dict[int, dict | None] = {}
        served: dict[int, list[dict]] = {}
        for m in models:
            if m.get("container") in running:
                port = int(m.get("port") or 8888)
                if port not in healths:
                    healths[port] = health(port)
                    served[port] = served_models(port)
        out = []
        job_state = self.job.as_dict(0) if self.job else None
        job_full = self.job.as_dict(200) if self.job else None
        for m in core.visible_models(models):
            port = int(m.get("port") or 8888)
            entry = dict(m)
            entry["status"] = core.derive_status(m, running, healths.get(port), job_state)
            if entry["status"] == "ready":
                mem = (healths.get(port) or {}).get("memory") or {}
                live = (healths.get(port) or {}).get("live") or {}
                entry["resident_gb"] = round(mem.get("active", 0) / 1e9, 1)
                entry["peak_gb"] = round(mem.get("peak", 0) / 1e9, 1)
                entry["connections"] = live.get("connections", 0)
                entry["decode_tps"] = live.get("decode_tokens_per_second", 0.0)
                entry["served"] = [s.get("id") for s in served.get(port, [])]
                entry["context_length"] = context_length(port)
                # what the engine will actually run at once, so the page can tell that the
                # streams box disagrees with the serving instance, not just the window
                entry["batch_size"] = (healths.get(port) or {}).get("max_batch_size")
            if job_full and job_full.get("model") == m["id"] and job_full.get("state") == "running":
                progress = core.job_progress(
                    job_full,
                    container_running=m.get("container") in running,
                    health=healths.get(port),
                    served=len(served.get(port, [])),
                    peak_percent=getattr(self.job, "peak", 0),
                )
                if self.job is not None:
                    self.job.peak = progress.get("peak", progress["percent"])
                entry["progress"] = progress
            recipe = self.recipe_for(m.get("recipe"))
            entry["recipe_label"] = recipe.get("label") or m.get("recipe")
            entry["overrides"] = dict(m.get("overrides") or {})
            entry["effective"] = core.effective_shape(recipe, m.get("overrides"))
            out.append(entry)
        return {
            "listen_port": self.registry.get("listen_port", 8899),
            "scanned_at": self.registry.get("scanned_at"),
            "last_diff": self.registry.get("last_diff", {"added": [], "removed": []}),
            "busy": bool(self.job and self.job.state == "running"),
            "job": job_full,
            "models": out,
            "recipes": [{"id": r.get("id"), "label": r.get("label"), "provider": r.get("provider"),
                         "applies_to": r.get("applies_to") or ["*"],
                         "template": bool(r.get("template")), "default": bool(r.get("default")),
                         "serving": r.get("serving") or {}} for r in self.recipes.get("recipes", [])],
        }

    # ---- actions -----------------------------------------------------
    def _env_for(self, model: dict) -> tuple[dict, list[str]]:
        recipe = core.effective_recipe(self.recipe_for(model.get("recipe")), model.get("overrides"))
        return core.recipe_env(recipe), core.recipe_args(recipe)

    def set_overrides(self, model_id: str, context=None, parallel=None, temperature=None) -> dict:
        """Pin this card's window / streams / temperature on top of its recipe (blank leaves a key)."""
        with self.lock:
            self.refresh()
            model = next((m for m in self.registry["models"] if m["id"] == model_id), None)
            if model is None:
                raise KeyError(model_id)
            current = dict(model.get("overrides") or {})
            for key, raw in (("CONTEXT", context), ("PARALLEL", parallel), ("TEMPERATURE", temperature)):
                if raw in (None, "", "null"):
                    continue
                field = {"CONTEXT": "context", "PARALLEL": "parallel", "TEMPERATURE": "temperature"}[key]
                current.update(core.validate_overrides(**{field: raw}))
            model["overrides"] = current
            model["configured"] = model.get("recipe") is not None
            self.save_registry()
            return self._model_view(model)

    def set_hermes_backend(self, model_id: str, on: bool = True) -> dict:
        """Mark which model serves this agent. Exclusive: only one card can hold it.

        Turning it on is a statement of fact about the deployment, so it is stored in the registry
        (models.json) rather than kept in the page — the panel then warns before ejecting that card.
        """
        with self.lock:
            self.refresh()
            ids = [m["id"] for m in self.registry["models"]]
            if model_id not in ids:
                raise KeyError(model_id)
            for m in self.registry["models"]:
                m["hermes_backend"] = bool(on) if m["id"] == model_id else False
            self.save_registry()
            return self._model_view(next(m for m in self.registry["models"] if m["id"] == model_id))

    def clear_overrides(self, model_id: str) -> dict:
        with self.lock:
            self.refresh()
            model = next((m for m in self.registry["models"] if m["id"] == model_id), None)
            if model is None:
                raise KeyError(model_id)
            model.pop("overrides", None)
            self.save_registry()
            return self._model_view(model)

    def _model_view(self, model: dict) -> dict:
        recipe = self.recipe_for(model.get("recipe"))
        return {**model, "effective": core.effective_shape(recipe, model.get("overrides"))}

    def gauges(self) -> dict:
        """Cached for a second — the page polls this alongside /api/state."""
        now = time.time()
        if self._gauges_at and (now - self._gauges_at) < 1.0 and self._gauges:
            return self._gauges
        self._gauges = system_gauges(MODEL_PORT)
        self._gauges_at = now
        return self._gauges

    def reload_model(self, model_id: str, recipe: str | None = None,
                     context=None, parallel=None, temperature=None) -> Job:
        """Change the shape and restart in one job: the numbers apply on the spot."""
        with self.lock:
            self.refresh()
            model = next((m for m in self.registry.get("models", []) if m["id"] == model_id), None)
            if model is None:
                raise KeyError(model_id)
            if recipe is not None:
                self.set_recipe(model_id, recipe or None)
            if context is not None or parallel is not None or temperature is not None:
                self.set_overrides(model_id, context, parallel, temperature)
            return self.start_job("reload", model_id)

    def start_job(self, action: str, model_id: str) -> Job:
        self.refresh()
        models = self.registry.get("models", [])
        model = next((m for m in models if m["id"] == model_id), None)
        if model is None:
            raise KeyError(model_id)
        if self.job and self.job.state == "running":
            raise RuntimeError("busy")

        running = running_containers()
        if action == "reload":
            # start.sh's own `restart` mode: it checks the new arguments before stopping,
            # so a bad pair of numbers never costs you the model that is serving.
            steps = core.load_plan(models, model_id, running)
        elif action == "eject":
            steps = core.eject_plan(models, model_id, running)
            if not steps:
                raise ValueError("not running")
        else:
            steps = core.load_plan(models, model_id, running)

        job = Job(action, model_id)
        self.job = job
        thread = threading.Thread(target=self._run_steps, args=(job, steps), daemon=True)
        thread.start()
        return job

    def _run_steps(self, job: Job, steps: list[dict]) -> None:
        try:
            for step in steps:
                target = next(m for m in self.registry["models"] if m["id"] == step["model"])
                if step["action"] == "eject":
                    env, args = {}, []
                else:
                    env, args = self._env_for(target)
                    if step["action"] == "restart":
                        args = ["restart"] + args
                code = self.runtime.run_script(target, step["script"], env, job, args)
                job.exit_code = code
                if code != 0:
                    job.state = "error"
                    job.log(f"{step['script']} exited {code}")
                    return
            job.state = "done"
        except Exception as exc:  # noqa: BLE001
            job.state = "error"
            job.log(f"job failed: {exc}")
        finally:
            job.ended_at = time.time()
