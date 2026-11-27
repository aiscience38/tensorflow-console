# tf-console

Load, eject and chat with the **TensorFold** models on a DGX Spark from a browser — one model
resident at a time, with live logs, token/s and context usage.

> This panel drives the TensorFold model repos on the box (`Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold`,
> `Inkling-2-Mini-DGX-Spark-TensorFold`). It has nothing to do with Google TensorFlow; "tf" here is
> TensorFold, and the panel is the file `tf-console`.

![the panel](docs/console.png)

**Open:** `http://10.10.10.2:8899` (LAN) · `http://100.92.10.72:8899` (Tailscale, any of your machines)

The page is one self-contained HTML file — no build, no CDN, no framework. Two ways to use it:

1. **Served by the console** (easiest): browse to either URL above from any computer or phone on the tailnet.
2. **As a local file**: copy `static/index.html` anywhere (Windows desktop, Mac, USB) and open it in a browser.
   The `+ host` button takes a console URL like `http://100.92.10.72:8899`; the picker remembers hosts in
   `localStorage`, so one file drives every box on the tailnet. The console answers CORS preflights for
   `file://` (null origin) and for any Tailscale `100.x` / LAN `10.x`, `192.168.x`, `172.16-31.x` origin, so the
   standalone file can actually reach it — but a random public website cannot.

## Install on another box

```bash
git clone https://github.com/aiscience38/tensorflow-console.git ~/tf-console
cd ~/tf-console
python3 -m unittest discover -s tests -q       # 96 tests, no GPU needed

mkdir -p ~/.config/systemd/user
cp tf-console.service ~/.config/systemd/user/
systemctl --user enable --now tf-console
loginctl enable-linger "$USER"                 # keep it up after logout
```

Requirements: the model repos cloned under `$HOME` (the panel finds them by name), docker, and the
`nvidia` container runtime. `models.json` in this repo is a **template** — the real one is written on
the box as models are discovered.

```
python3 -m unittest discover -s tests -v      # 96 tests, no GPU needed
systemctl --user status tf-console            # the panel
systemctl --user restart tf-console
journalctl --user -u tf-console -f
```

## What it does

| Area | Behaviour |
|---|---|
| **Model list** | Scanned from disk, not hardcoded: every `*TensorFold*` repo under `$HOME` with a `scripts/config.sh` becomes a loadable model (container, port, name read from that file), and every directory under `~/models/*` or the HF cache appears as *downloaded, no launcher yet*. `↻ Refresh models` rescans on demand, and the page rescans on load. New downloads show up without editing any file. |
| **Load / Eject** | `./start.sh` / `./stop.sh` in the model's repo, log streamed line by line into the Log drawer. A load stops any other running registered model first — both repos bind **8888**, so one model at a time is enforced here, not by convention. While a load or eject runs, a progress bar appears under the header (step 1–6, elapsed seconds) and disappears when the job ends. It never invents a percentage: each step is a real event — the stop line, the prepare/build line, the container existing, `/health` answering, the model answering. |
| **Parameters** | Each card carries **ctx · streams · temp**, prefilled from its recipe. Type, press Enter, and the action becomes **Reload to apply**: the new numbers are validated (1k–512k, 1–64 streams, 0–2) and written into the recipe *before* the running server is stopped, so a rejected value can never leave the box with nothing loaded. A poll cannot rebuild a card under your caret. |
| **Chat** | Streaming chat like LM Studio: multi-turn history, temperature, max tokens, and after every reply **TTFT**, generation tokens, **tok/s**, total ms, and **context used / context length** with a bar. TTFT is measured client-side of the model (request → first non-empty delta); tok/s prefers the engine's own `generation_tokens` / `decode_seconds` delta so a reply that arrives in one burst cannot report a fake rate. Token counts come from the server's `usage` when it sends one, otherwise they are marked "≈". |
| **Gauges** | RAM used / total (and page cache, which on a unified-memory box is what "free" really means) plus GPU util, 20 s peak, °C and W from `nvidia-smi`. |
| **Boot** | An optional user unit starts one card at boot through `boot-start.py`, which reads this panel's own registry and recipes — including any pinned ctx/streams — so what the panel shows is what comes up. No second copy of the numbers to drift. |

## Measured on this box

DGX Spark, GB10, 121 GiB unified memory — every number below was read from this panel on this machine.

| card | ctx × streams | load | resident | chat |
|---|---|---|---|---|
| `qwen38-flash-next` (`mia`) | 262144 × 5 | **49 s** | **81.0 GB** | 47.5 tok/s (28 tokens, 25 of them reasoning) |
| `inkling2-mini` (`inkling-max`) | 524288 × 1 | 44 s | 35.3 GB | – |
| `inkling2-mini` (`inkling-long`) | 524288 × 7 | 47 s | 91.5 GB | – |

Qwen went from **116 GiB free to 37.9 GiB free**, i.e. it wants the box to itself. Its repo asks for
~107 GiB of `MemAvailable` to start at 262144 × 5 and refuses `PARALLEL=8` at a full window; the fp8
KV cache is ~4.8 GiB per stream at that window, on top of ~81 GiB of weights.

Inkling is the opposite profile: ~25.5 GB of weights and engine, then about **4.9 GB per stream at 256k
and 9.4 GB at 512k**. Eight 512k streams needs 73.70 GiB against a 73.50 GiB budget and is refused;
512k is the model's own ceiling, so 1048576 is not offered.

The number that decides whether a card fits is **ctx × streams** — every stream reserves its whole
window, whether you fill it or not.

## Recipes

`recipes.json` is the preset library. A model is bound to one recipe by id; the card shows the shape,
and the ctx/streams boxes are that recipe's numbers until you change them.

- `mia` — the default: Qwen's native 262144 window, 5 streams, fp8 KV, vision on, MTP drafts.
- `qwen38-live` — captured from a running container with `docker inspect`, kept for comparison.
- `inkling-max` / `inkling-long` / `inkling-stock` — 512k × 1, 512k × 7, and the repo's 256k × 8.
- `stock` — nothing injected: the repo's own defaults.

A recipe only appears on models it can serve (`applies_to`), so a Qwen shape cannot land on Inkling.
`DRAFTS` is a switch (`0`/`1`), not a count — the number of drafts lives in `TF_FLASHNEXT_DRAFTS`.
Vision limits belong in `env`; `start.sh` turns them into serve flags itself.

## Files

```
app.py            HTTP routes (stdlib ThreadingHTTPServer)
runtime.py        docker, repo scripts, the model API, SSE chat with timing
core.py           discovery, registry merge, status, plans, stats — pure, unit-tested
models.json       registry cache: your choices (recipe, ctx/streams, hermes_backend) survive rescans
recipes.json      the recipe library
static/index.html the panel (no build step, no CDN)
tests/            96 unit tests (core logic + registry concurrency)
docs/console.png  what it looks like
boot-start.py     bring one card up at boot, as the panel has it
```

## Safety notes

- Whichever card you mark **`hermes backend`** is the model serving the agent on that box. Ejecting or
  restarting it cuts that link until it is loaded again — the card says so and Eject needs a second click.
  The shipped `models.json` is a template with no flag set.
- `stop.sh` reports requests still running before it cuts them off; the job log shows it.
- The console holds no credentials. It runs as your user under `systemd --user` and binds `:8899`; the
  model API itself is on `:8888`.
