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

```
python3 -m unittest discover -s tests -v      # 93 tests, no GPU needed
systemctl --user status tf-console            # the panel
systemctl --user restart tf-console
journalctl --user -u tf-console -f
```

## What it does

| Area | Behaviour |
|---|---|
| **Model list** | Scanned from disk, not hardcoded: every `*TensorFold*` repo under `$HOME` with a `scripts/config.sh` becomes a loadable model (container, port, name read from that file), and every directory under `~/models/*` or the HF cache appears as *downloaded, no launcher yet*. `↻ Refresh models` rescans on demand, and the page rescans on load. New downloads show up without editing any file. |
| **Load / Eject** | `./start.sh` / `./stop.sh` in the model's repo, log streamed line by line into the Log drawer. A load stops any other running registered model first — both repos bind **8888**, so one model at a time is enforced here, not by convention. While a load or eject runs, a progress bar appears under the header (step 1–6, elapsed seconds) and disappears when the job ends. It never invents a percentage: each step is a real event — the stop line, the prepare/build line, the container existing, `/health` answering, the model answering. |
| **Chat** | Streaming chat like LM Studio: multi-turn history, temperature, max tokens, and after every reply **TTFT**, generation tokens, **tok/s**, total ms, and **context used / context length** with a bar. TTFT is measured client-side of the model (request → first non-empty delta); tok/s uses generation time only. Token counts come from the server's `usage` when it sends one, otherwise they are marked "≈". |
| **Recipes** | `recipes.json` holds named presets. `serving` keys become the `start.sh` environment (`CONTEXT`, `PARALLEL`, `MAX_TOKENS`, `TEMPERATURE`, `TOP_P`, `TOP_K`, `THINKING`, `DRAFTS`, `VISION`…), `env` carries every `TF_*` / `TENSORFOLD_*` engine knob, `args` are extra `tensorfold-native serve` flags. Bind one to each model in the panel. |


### Inkling measured on this box (2026-11-26, DGX Spark, 117 GiB free)

| card | window | streams | start | resident | verdict |
|---|---|---|---|---|---|
| `inkling-max` | 524288 | 1 | 44 s | 35.3 GB | **serves** — biggest prompt cache, serial |
| `inkling-long` | 524288 | 7 | 47 s | 91.5 GB | **serves** — the most streams that fit |
| `inkling-long` @8 | 524288 | 8 | fails | – | engine refuses: needs 73.70 GiB, budget leaves 73.50 |
| `inkling-max` @1M | 1048576 | 1 | fails | – | engine refuses: window is the model's own ceiling, it reserves 1,024 tokens above `--context` |
| `inkling-stock` | 262144 | 8 | 7 min (build) | 64.6 GB | serves |

The engine's own words when a card does not fit, taken from the job log:

```
error: --parallel 8 needs 73.70 GiB at a 525312-token window, and the CUDA memory
budget leaves 73.50 GiB after the weights: 7 streams fit
```

So the box's honest Inkling envelope is **512k for a single stream, or 7 streams at 512k**,
or 8 streams at 256k. It is not a settings problem — the KV alone is 18.2 KiB a token.

### Two ways this panel used to lie about a thinking model

- **tok/s from a burst.** Inkling can deliver a whole answer in one SSE burst; client-side
  timing then measures the burst, not the decode, and read 2,188 tok/s on a real 66 tok/s
  answer. The engine's `generation_tokens_total` / `request_decode_seconds_sum` delta now wins
  whenever it moved, and the stream figure stays visible as `stream_tok_per_s`.
- **An empty answer.** Inkling streams `reasoning_content` first, so the old 512-token default
  reply budget ran out inside the thinking and the bubble came back blank. The default is 4096
  now, reasoning is counted, and if the budget still runs out mid-thought the panel shows the
  thinking labelled `thinking only · raise max tokens` instead of nothing.


### Changing the window and the streams from the panel

Every card now carries two boxes under its recipe: **ctx** (in thousands of tokens) and **streams**.
They pin that card's `CONTEXT`/`PARALLEL` on top of the recipe — the load actually uses them, not just
the label, and the values survive a restart (they are stored on the model in `models.json`). A pinned box
is outlined, `reset` drops back to the recipe's own numbers, and a card with no launcher still shows the
effective shape, so you can see what a load *would* ask for before starting one.

`POST /api/models/<id>/overrides {"context": 524288, "parallel": 1}` sets them,
`POST /api/models/<id>/overrides-clear` resets. Values are validated against what this model can actually serve
(context 1024–**524288**, streams 1–64) and a bad value comes back as a message in the panel.

### What one stream costs (measured on this box, same model, same window)

| window | 1 stream | 2 streams | cost of the 2nd stream |
|---|---|---|---|
| 262144 | 30.08 GB | 35.01 GB | **4.93 GB** |
| 524288 | 35.33 GB | 44.69 GB | **9.36 GB** |

Fixed cost (weights + engine, no streams) is ~25.5 GB; every stream then reserves its whole window,
so a stream at 512k costs almost exactly what the engine prints at load: `8.72 GiB each at a
524288-token window`. That is why 8 × 512k cannot fit on 121 GB and 7 × 512k just does.

### Starting a model at boot

`inkling2-tf.service` (user unit, enabled) runs `~/tf-console/boot-start.py`, which reads the panel's own
`models.json` + `recipes.json`, resolves the card **including any pinned ctx/streams**, and starts it.
Whatever the panel shows for that card is what comes up after a reboot — there is no second copy of the
numbers. `qwen38-tf.service` is disabled. Log: `~/tf-console/boot-start.log`.

## Recipes — standardised per author

`recipes.json` ships with:

- **`mia` — the default** (`"default_recipe": "mia"`, `default: true`). Mia's own configuration for
  Qwen3.8-Flash-Next, taken from the repo README's Configuration table: `CONTEXT=262144` (the native
  window, the maximum — this engine has no YaRN) and `PARALLEL=5` requests decoded together, fp8 KV,
  vision on, `DRAFTS=1` with `TF_FLASHNEXT_DRAFTS=6`. A model that has no recipe of its own is bound to
  this one on discovery; a recipe you **clear** by hand stays cleared (`recipe_cleared`).
- `qwen38-live` — captured from the running `qwen38-flash-next-tf` container on 2026-11-26
  (`docker inspect`): 262 144 window, fp8 KV, 4 lanes, 6 MTP drafts, vision on, the whole
  `TF_FLASHNEXT_*` set. Kept as the "what was serving before" comparison.
- `inkling-stock` — the Inkling repo's defaults: `CONTEXT=262144` and `PARALLEL=8` slots, `DRAFTER=dflash2`.
- `stock` — nothing injected; the repo's own defaults, for comparisons.
- `unlosth` — a **template** (`template: true`), empty until its card is pasted in.

`DRAFTS` is a switch, not a count: `start.sh` rejects anything but `0`/`1`. The number of drafts lives
in `TF_FLASHNEXT_DRAFTS`. Vision limits (`TENSORFOLD_MAX_IMAGES`, `MAX_VIDEOS`, `TENSORFOLD_VIDEO_TOKENS`)
belong in `env` — `start.sh` turns them into the serve flags itself, so also listing them in `args`
passes every flag twice.

Each card shows the bound recipe's shape under the dropdown (`256k ctx · 5 streams · FP8 KV · drafts`),
so the window and stream count are visible without opening the JSON.

To standardise a new one, copy a block and fill it:

```json
{
  "id": "unlosth",
  "label": "unlosth · 3.8 flash next",
  "provider": "unlosth",
  "template": false,
  "serving": { "CONTEXT": "131072", "PARALLEL": "2", "MAX_TOKENS": "16384", "TEMPERATURE": "0.9" },
  "env": { "TF_FLASHNEXT_CHUNK": "2048", "TENSORFOLD_MEMORY_RESERVE_GIB": "9" },
  "args": ["--kv-cache", "fp8"]
}
```

Anything left out falls through to the repo default. Check what a recipe will actually run with:

```
cd ~/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold && DRY_RUN=1 CONTEXT=131072 ./start.sh
```

## Layout

```
app.py            HTTP routes (stdlib ThreadingHTTPServer)
runtime.py        docker, repo scripts, the model API, SSE chat with timing
core.py           discovery, registry merge, status, plans, stats — pure, unit-tested
models.json       registry cache: user choices (recipe, hermes_backend, label) survive rescans
recipes.json      the recipe library
static/index.html the panel (no build step, no CDN)
tests/             93 unit tests
docs/console.png   what it looks like
```

## Safety notes

- Whichever card you mark **`hermes backend`** in the panel is the model serving the agent you
  talk to from the same box. Ejecting or restarting it cuts that link until it is loaded again —
  the card warns, and Eject needs a second click. Which model that is depends on your deployment;
  this shipped `models.json` is a template with no flag set.
- `stop.sh` reports requests still running before it cuts them off; the job log shows it.
- The console holds no credentials and runs as `yobmalphy` under `systemd --user` with
  `Linger=yes`, so it survives logout.
