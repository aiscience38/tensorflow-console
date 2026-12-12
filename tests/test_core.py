"""Tests for the pure half of tf-console. Run: python3 -m unittest discover -s tests -v"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import core  # noqa: E402

QWEN = """
CONTAINER_NAME=qwen38-flash-next-tf
PORT=8888
HOST=0.0.0.0
IMAGE=tensorfold-qwen38:${TF_TAG:-v1.2.7-93a2e93}
SERVED_NAME="${SERVED_NAME:-Qwen3.8-Flash-Next}"
"""

INK = """
CONTAINER_NAME=inkling2-mini-tf
PORT=8888
MODEL_MOUNT=/models/ink
IMAGE=tensorfold-inkling2:${TF_TAG:-v1.2.7-93a2e93}
"""


class TestConfigParse(unittest.TestCase):
    def test_plain_and_default_values(self):
        cfg = core.parse_config_sh(QWEN)
        self.assertEqual(cfg["CONTAINER_NAME"], "qwen38-flash-next-tf")
        self.assertEqual(cfg["PORT"], "8888")
        self.assertEqual(cfg["IMAGE"], "tensorfold-qwen38:v1.2.7-93a2e93")
        self.assertEqual(cfg["SERVED_NAME"], "Qwen3.8-Flash-Next")

    def test_comments_ignored(self):
        cfg = core.parse_config_sh("# CONTAINER_NAME=no\nREAL=yes\n")
        self.assertNotIn("CONTAINER_NAME", cfg)
        self.assertEqual(cfg["REAL"], "yes")

    def test_model_id_strips_tf_suffix(self):
        self.assertEqual(core.model_id_from_container("inkling2-mini-tf"), "inkling2-mini")
        self.assertEqual(core.model_id_from_container("qwen38-flash-next-tf"), "qwen38-flash-next")


class TestDiscovery(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for name, body in (
            ("Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold", QWEN),
            ("Inkling-2-Mini-DGX-Spark-TensorFold", INK),
        ):
            d = self.root / name
            (d / "scripts").mkdir(parents=True)
            (d / "scripts" / "config.sh").write_text(body)
            (d / "start.sh").write_text("#!/bin/bash\n")
            (d / "stop.sh").write_text("#!/bin/bash\n")
        (self.root / "not-a-model").mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def test_finds_both_launchers(self):
        found = {m["id"]: m for m in core.discover_repos(self.root)}
        self.assertEqual(set(found), {"qwen38-flash-next", "inkling2-mini"})
        self.assertTrue(found["inkling2-mini"]["loadable"])
        self.assertEqual(found["inkling2-mini"]["port"], 8888)
        self.assertEqual(found["qwen38-flash-next"]["label"], "Qwen3.8-Flash-Next")

    def test_assets_without_launcher(self):
        models = self.root / "models" / "hf"
        (models / "Inkling-2-Mini").mkdir(parents=True)
        (models / "Inkling-2-Mini" / "config.json").write_text("{}")
        assets = core.discover_assets([self.root / "models"], self.root / "nope", size=False)
        self.assertEqual([a["label"] for a in assets], ["hf"])
        nested = core.discover_assets([models], self.root / "nope", size=False)
        self.assertEqual(nested[0]["id"], "inkling-2-mini")
        self.assertFalse(nested[0]["loadable"])


class TestMerge(unittest.TestCase):
    def setUp(self):
        self.cached = {
            "listen_port": 8899,
            "models": [
                {"id": "qwen38-flash-next", "label": "Qwen", "recipe": "qwen38-live", "hermes_backend": True, "label_override": "Atlas"},
                {"id": "gone", "label": "Deleted model", "recipe": "stock"},
            ],
        }
        self.discovered = {
            "scanned_at": "2026-11-26T20:00:00",
            "launchers": [
                {"id": "qwen38-flash-next", "label": "Qwen3.8-Flash-Next", "container": "qwen38-flash-next-tf", "port": 8888, "repo": "/r/q", "loadable": True},
                {"id": "inkling2-mini", "label": "Inkling", "container": "inkling2-mini-tf", "port": 8888, "repo": "/r/i", "loadable": True},
            ],
            "assets": [{"id": "ornith-1-5", "label": "ornith-1.5", "loadable": False, "path": "/m/ornith"}],
        }

    def test_user_choices_survive_refresh(self):
        merged = core.merge_registry(self.cached, self.discovered)
        qwen = next(m for m in merged["models"] if m["id"] == "qwen38-flash-next")
        self.assertEqual(qwen["recipe"], "qwen38-live")
        self.assertTrue(qwen["hermes_backend"])
        self.assertEqual(qwen["label"], "Atlas")            # override wins
        self.assertFalse(qwen["missing"])
        self.assertTrue(qwen["configured"])

    def test_disappeared_model_marked_not_deleted(self):
        merged = core.merge_registry(self.cached, self.discovered)
        gone = next(m for m in merged["models"] if m["id"] == "gone")
        self.assertTrue(gone["missing"])

    def test_new_model_arrives_unconfigured(self):
        merged = core.merge_registry(self.cached, self.discovered)
        ink = next(m for m in merged["models"] if m["id"] == "inkling2-mini")
        self.assertIsNone(ink["recipe"])
        self.assertFalse(ink["configured"])

    def test_new_model_gets_the_default_recipe(self):
        merged = core.merge_registry(self.cached, self.discovered, default_recipe="mia")
        ink = next(m for m in merged["models"] if m["id"] == "inkling2-mini")
        self.assertEqual(ink["recipe"], "mia")
        self.assertTrue(ink["configured"])

    def test_existing_binding_beats_the_default(self):
        merged = core.merge_registry(self.cached, self.discovered, default_recipe="mia")
        qwen = next(m for m in merged["models"] if m["id"] == "qwen38-flash-next")
        self.assertEqual(qwen["recipe"], "qwen38-live")

    def test_deliberate_clear_survives_the_default(self):
        cached = {"models": [{"id": "inkling2-mini", "recipe": None, "recipe_cleared": True}]}
        merged = core.merge_registry(cached, self.discovered, default_recipe="mia")
        ink = next(m for m in merged["models"] if m["id"] == "inkling2-mini")
        self.assertIsNone(ink["recipe"])
        self.assertFalse(ink["configured"])

    def test_default_recipe_id_prefers_the_named_key(self):
        self.assertEqual(core.default_recipe_id({"default_recipe": "mia", "recipes": []}), "mia")
        self.assertEqual(core.default_recipe_id({"recipes": [{"id": "a"}, {"id": "b", "default": True}]}), "b")
        self.assertIsNone(core.default_recipe_id({"recipes": [{"id": "a"}]}))

    def test_launchable_models_sort_first(self):
        merged = core.merge_registry(self.cached, self.discovered)
        self.assertTrue(merged["models"][0]["loadable"])


class TestStatus(unittest.TestCase):
    entry = {"id": "a", "container": "a-tf", "loadable": True, "missing": False}

    def test_states(self):
        self.assertEqual(core.derive_status(self.entry, set(), None, None), "stopped")
        self.assertEqual(core.derive_status(self.entry, {"a-tf"}, None, None), "starting")
        self.assertEqual(core.derive_status(self.entry, {"a-tf"}, {"status": "ok"}, None), "ready")
        job = {"model": "a", "state": "running", "action": "load"}
        self.assertEqual(core.derive_status(self.entry, set(), None, job), "loading")
        job = {"model": "a", "state": "running", "action": "eject"}
        self.assertEqual(core.derive_status(self.entry, {"a-tf"}, None, job), "stopping")
        job = {"model": "a", "state": "error", "action": "load"}
        self.assertEqual(core.derive_status(self.entry, set(), None, job), "error")

    def test_missing_files_are_an_error(self):
        self.assertEqual(core.derive_status({"id": "x", "missing": True}, set(), None, None), "error")


class TestPlans(unittest.TestCase):
    def setUp(self):
        self.models = [
            {"id": "qwen", "container": "qwen-tf", "loadable": True},
            {"id": "ink", "container": "ink-tf", "loadable": True},
            {"id": "orphan", "loadable": False},
        ]

    def test_load_stops_the_other_model_first(self):
        plan = core.load_plan(self.models, "ink", {"qwen-tf"})
        self.assertEqual([s["action"] for s in plan], ["eject", "load"])
        self.assertEqual(plan[0]["model"], "qwen")

    def test_load_when_nothing_runs(self):
        plan = core.load_plan(self.models, "ink", set())
        self.assertEqual([s["action"] for s in plan], ["load"])

    def test_loading_the_resident_model_restarts_it(self):
        plan = core.load_plan(self.models, "qwen", {"qwen-tf"})
        self.assertEqual([s["action"] for s in plan], ["restart"])

    def test_unloadable_target_raises(self):
        with self.assertRaises(ValueError):
            core.load_plan(self.models, "orphan", set())

    def test_unknown_target_raises(self):
        with self.assertRaises(KeyError):
            core.load_plan(self.models, "nope", set())

    def test_eject_noop_when_stopped(self):
        self.assertEqual(core.eject_plan(self.models, "ink", set()), [])

    def test_eject_when_running(self):
        plan = core.eject_plan(self.models, "ink", {"ink-tf"})
        self.assertEqual(plan, [{"action": "eject", "model": "ink", "script": "stop.sh"}])


class TestStats(unittest.TestCase):
    def test_known_numbers(self):
        st = core.chat_stats(0.5, 2.5, 100, 1000, 262144)
        self.assertEqual(st["ttft_ms"], 500)
        self.assertEqual(st["tok_per_s"], 50.0)          # 100 tok over 2.0 s of generate
        self.assertEqual(st["context_used"], 1100)
        self.assertEqual(st["context_pct"], 0.4)

    def test_no_tokens_no_crash(self):
        st = core.chat_stats(0.0, 0.0, 0, 0, None)
        self.assertEqual(st["tok_per_s"], 0.0)
        self.assertEqual(st["context_pct"], 0.0)

    def test_fast_reply_does_not_divide_by_zero(self):
        st = core.chat_stats(0.3, 0.31, 1, 10, 8192)
        self.assertEqual(st["tok_per_s"], 0.0)


class TestRecipes(unittest.TestCase):
    def test_flatten(self):
        recipe = {"serving": {"CONTEXT": "131072"}, "env": {"TF_X": 1}, "args": ["--kv-cache", "fp8"]}
        self.assertEqual(core.recipe_env(recipe), {"CONTEXT": "131072", "TF_X": "1"})
        self.assertEqual(core.recipe_args(recipe), ["--kv-cache", "fp8"])

    def test_empty_recipe(self):
        self.assertEqual(core.recipe_env({}), {})
        self.assertEqual(core.recipe_args({}), [])


class TestProgress(unittest.TestCase):
    def mk(self, action="load", state="running", lines=None):
        return {"action": action, "state": state, "model": "qwen", "elapsed": 12.0, "lines": lines or []}

    def test_just_started(self):
        p = core.job_progress(self.mk(), container_running=False, health=None, served=0)
        self.assertEqual((p["percent"], p["label"], p["stage"]), (5, "starting", 1))
        self.assertTrue(p["indeterminate"])

    def test_ejecting_the_other_model_first(self):
        p = core.job_progress(self.mk(lines=["$ bash stop.sh in /repo"]), False, None, 0)
        self.assertEqual(p["percent"], 12)
        self.assertEqual(p["label"], "ejecting the other model")

    def test_preparing_image_is_the_long_stage(self):
        p = core.job_progress(self.mk(lines=["running scripts/prepare.sh", "docker build -t x ."]), False, None, 0)
        self.assertEqual(p["percent"], 40)
        self.assertEqual(p["label"], "building the image")

    def test_container_up_but_no_health(self):
        p = core.job_progress(self.mk(lines=["$ bash start.sh"]), True, None, 0)
        self.assertEqual((p["percent"], p["label"]), (72, "warming up"))

    def test_health_up_but_not_serving_yet(self):
        p = core.job_progress(self.mk(), True, {"status": "ok"}, 0)
        self.assertEqual((p["percent"], p["label"], p["stage"]), (92, "serving shortly", 6))

    def test_ready_is_finished(self):
        p = core.job_progress(self.mk(), True, {"status": "ok"}, 1)
        self.assertEqual((p["percent"], p["label"]), (100, "ready"))
        self.assertFalse(p["indeterminate"])

    def test_failure_is_shown_not_hidden(self):
        p = core.job_progress(self.mk(state="error"), False, None, 0)
        self.assertTrue(p["failed"])
        self.assertEqual(p["label"], "failed — open the log")

    def test_eject_progress(self):
        up = core.job_progress(self.mk(action="eject"), True, None, 0)
        gone = core.job_progress(self.mk(action="eject"), False, None, 0)
        done = core.job_progress(self.mk(action="eject", state="done"), False, None, 0)
        self.assertEqual((up["percent"], gone["percent"], done["percent"]), (60, 95, 100))
        self.assertEqual(done["label"], "stopped")
        self.assertEqual(up["stages"], 3)

    def test_done_load_reads_ready(self):
        p = core.job_progress(self.mk(state="done"), False, None, 0)
        self.assertEqual((p["percent"], p["label"]), (100, "ready"))

    def test_command_echo_alone_is_not_a_launch(self):
        """The job's first line is always `$ bash start.sh …` — that is not a container."""
        p = core.job_progress({"action": "load", "state": "running",
                               "lines": ["$ bash start.sh --kv-cache fp8 in /home/x/repo"]},
                              container_running=False, health=None, served=0)
        self.assertEqual(p["percent"], 5)
        self.assertEqual(p["label"], "starting")

    def test_docker_build_reads_as_building_the_image(self):
        p = core.job_progress({"action": "load", "state": "running",
                               "lines": ["$ bash start.sh in /repo",
                                         "docker build -t tensorfold-inkling2:c4-dc2ca8a -f - /tmp/build"]},
                              container_running=False, health=None, served=0)
        self.assertEqual(p["label"], "building the image")
        self.assertTrue(p["indeterminate"])

    def test_progress_never_goes_backwards(self):
        """The log scrolls: a later snapshot must not drop the bar back to an earlier stage."""
        first = core.job_progress({"action": "load", "state": "running",
                                   "lines": ["docker build -t x"]},
                                  container_running=False, health=None, served=0)
        later = core.job_progress({"action": "load", "state": "running",
                                   "lines": ["$ bash start.sh in /repo"]},
                                  container_running=False, health=None, served=0,
                                  peak_percent=first["peak"])
        self.assertEqual(first["percent"], 40)
        self.assertEqual(later["percent"], 40)
        self.assertEqual(later["peak"], 40)

    def test_running_job_keeps_its_high_water_mark(self):
        p = core.job_progress(self.mk(), True, None, 0, peak_percent=92)
        self.assertEqual(p["percent"], 92)
        self.assertEqual(p["stage"], 5)          # the stage the log points at, not a fake 6


class TestRateFromMetrics(unittest.TestCase):
    def test_delta_over_decode_seconds(self):
        before = {"generation_tokens": 1000, "decode_seconds": 20.0}
        after = {"generation_tokens": 1028, "decode_seconds": 20.5}
        r = core.rate_from_metrics(before, after)
        self.assertEqual(r["tokens"], 28)
        self.assertEqual(r["tok_per_s"], 56.0)

    def test_idle_turn_returns_nothing(self):
        snap = {"generation_tokens": 10, "decode_seconds": 1.0}
        self.assertEqual(core.rate_from_metrics(snap, snap), {})

    def test_missing_snapshot_returns_nothing(self):
        self.assertEqual(core.rate_from_metrics(None, {"generation_tokens": 1, "decode_seconds": 1}), {})


class TestShippedJson(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((Path(__file__).resolve().parent.parent / "recipes.json").read_text())
        self.by_id = {r["id"]: r for r in self.data["recipes"]}

    def test_recipes_parse_and_are_addressable(self):
        ids = [r["id"] for r in self.data["recipes"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn("mia", ids)
        self.assertIn("unlosth", ids)
        for r in self.data["recipes"]:
            self.assertIsInstance(r.get("serving", {}), dict)

    def test_default_recipe_points_at_a_real_entry(self):
        self.assertIn(self.data["default_recipe"], self.by_id)
        self.assertTrue(self.by_id[self.data["default_recipe"]]["default"])

    def test_mia_recipe_is_max_context_and_repo_streams(self):
        mia = self.by_id["mia"]
        self.assertFalse(mia["template"])
        self.assertEqual(mia["serving"]["CONTEXT"], "262144")   # the native window, the maximum
        self.assertEqual(mia["serving"]["PARALLEL"], "5")       # Mia repo default
        self.assertEqual(mia["serving"]["DRAFTS"], "1")         # 0/1 only; the count is TF_FLASHNEXT_DRAFTS
        self.assertEqual(mia["env"]["TF_FLASHNEXT_DRAFTS"], "6")
        self.assertEqual(mia["serving"]["KV_DTYPE"], "fp8")

    def test_inkling_recipe_is_max_context_and_repo_streams(self):
        ink = self.by_id["inkling-stock"]
        self.assertEqual(ink["serving"]["CONTEXT"], "262144")
        self.assertEqual(ink["serving"]["PARALLEL"], "8")       # Inkling repo default
        self.assertEqual(ink["serving"]["DRAFTER"], "dflash2")

    def test_inkling_long_recipe_keeps_the_footprint(self):
        """The bigger window card: 512k with all 8 streams."""
        long_r = self.by_id["inkling-long"]
        self.assertEqual(long_r["serving"]["CONTEXT"], "524288")
        self.assertEqual(long_r["serving"]["PARALLEL"], "7")   # 8 is 0.2 GiB over the engine budget
        self.assertFalse(long_r["default"])          # the recommended card stays the default

    def test_inkling_max_recipe_is_one_stream_at_the_ceiling(self):
        r = self.by_id["inkling-max"]
        self.assertEqual(r["serving"]["CONTEXT"], "524288")   # 512k is this box's usable ceiling
        self.assertEqual(r["serving"]["PARALLEL"], "1")
        self.assertFalse(r["default"])

    def test_an_empty_cache_stub_is_not_a_model(self):
        # models--Qwen--Qwen3-TTS-* sat in the grid as two "models"; both folders hold 12 KB and no weights.
        with tempfile.TemporaryDirectory() as tmp:
            stub = pathlib.Path(tmp) / "models--Qwen--Qwen3-TTS-12Hz-1.7B-VoiceDesign"
            (stub / "refs").mkdir(parents=True)
            (stub / "refs" / "main").write_text("abc123")
            self.assertEqual(core.classify_asset(stub)["kind"], "empty")

    def test_a_voice_model_is_kept_out_of_the_chat_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            tts = pathlib.Path(tmp) / "models--Qwen--Qwen3-TTS-VoiceDesign"
            snap = tts / "snapshots" / "abc"
            snap.mkdir(parents=True)
            (snap / "config.json").write_text(json.dumps({"model_type": "qwen3_tts", "architectures": ["Qwen3TTSForConditionalGeneration"]}))
            (snap / "model.safetensors").write_bytes(b"0" * 100)
            self.assertEqual(core.classify_asset(tts)["kind"], "audio")

    def test_a_language_model_is_recognised_from_its_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            llm = pathlib.Path(tmp) / "models--nvidia--Qwen3.8-Flash-Next"
            snap = llm / "snapshots" / "def"
            snap.mkdir(parents=True)
            (snap / "config.json").write_text(json.dumps({"model_type": "qwen3_moe", "architectures": ["Qwen3MoeForCausalLM"]}))
            (snap / "model.safetensors").write_bytes(b"0" * 100)
            self.assertEqual(core.classify_asset(llm)["kind"], "chat")

    def test_a_defaulted_variable_is_read_from_the_config(self):
        # qwen picks its weights with `: "${MODEL_ID:=nvidia/Qwen3.8-Flash-Next-FP4-Local}"`
        cfg = core.parse_config_sh(': "${MODEL_ID:=nvidia/Qwen3.8-Flash-Next-FP4-Local}"\nHF_CACHE="/tmp/hf"\n')
        self.assertEqual(cfg["MODEL_ID"], "nvidia/Qwen3.8-Flash-Next-FP4-Local")
        self.assertEqual(cfg["HF_CACHE"], "/tmp/hf")

    def test_a_launcher_owns_its_own_weights_and_drafter(self):
        # The card list showed Inkling three times: launcher, weights folder, drafter folder.
        repos = [{
            "id": "inkling2-mini", "loadable": True, "repo": "/home/u/Inkling-2-Mini-DGX-Spark-TensorFold",
            "model_dir": "/models/hf/Inkling-2-Mini", "drafter_dir": "/models/hf/Inkling-2-Mini-DFlash2",
            "model_id": "", "ablit_id": "",
        }]
        assets = [
            {"id": "inkling-2-mini", "label": "Inkling-2-Mini", "where": "models/hf", "size_gb": 27.4,
             "path": "/home/u/models/hf/Inkling-2-Mini"},
            {"id": "inkling-2-mini-dflash2", "label": "Inkling-2-Mini-DFlash2", "where": "models/hf", "size_gb": 1.7,
             "path": "/home/u/models/hf/Inkling-2-Mini-DFlash2"},
            {"id": "qwen-qwen3-tts", "label": "Qwen/Qwen3-TTS", "where": "hf-cache", "size_gb": 3.2,
             "path": "/home/u/.cache/huggingface/hub/models--Qwen--Qwen3-TTS"},
        ]
        loose = core.attach_assets(repos, assets)
        self.assertEqual([a["id"] for a in loose], ["qwen-qwen3-tts"])   # unrelated download survives
        self.assertEqual(round(repos[0]["attached_gb"], 1), 29.1)

    def test_a_repo_that_mounts_the_hf_cache_owns_its_checkpoint(self):
        # qwen's launcher mounts the whole HF cache; the models--* folder is the same model.
        repos = [{"id": "qwen38-flash-next", "loadable": True, "model_dir": "", "drafter_dir": "",
                  "model_id": "nvidia/Qwen3.8-Flash-Next-FP4-Local", "ablit_id": ""}]
        assets = [{"id": "nvidia-qwen3-8-flash-next-fp4-local", "label": "nvidia/Qwen3.8-Flash-Next-FP4-Local",
                   "where": "hf-cache", "size_gb": 61.0, "path": "/home/u/.cache/huggingface/hub/models--nvidia--Qwen3.8-Flash-Next-FP4-Local"}]
        self.assertEqual(core.attach_assets(repos, assets), [])
        self.assertEqual(repos[0]["attached"][0]["size_gb"], 61.0)

    def test_a_different_quant_of_the_same_family_stays_its_own_card(self):
        repos = [{"id": "qwen38-flash-next", "loadable": True, "model_dir": "", "drafter_dir": "",
                  "model_id": "nvidia/Qwen3.8-Flash-Next-FP4-Local", "ablit_id": ""}]
        assets = [{"id": "qwen-qwen3-8-flash-next-bf16", "label": "Qwen/Qwen3.8-Flash-Next-bf16",
                   "where": "hf-cache", "size_gb": 120.0, "path": "/home/u/.cache/huggingface/hub/models--Qwen--Qwen3.8-Flash-Next-bf16"}]
        self.assertEqual(len(core.attach_assets(repos, assets)), 1)

    def test_folded_assets_stop_being_listed_as_their_own_models(self):
        # Previously the folded rows came back as "missing" cards; they must be dropped instead.
        cached = {"models": [
            {"id": "inkling2-mini", "source": "repo", "loadable": True},
            {"id": "inkling-2-mini", "source": "asset", "path": "/home/u/models/hf/Inkling-2-Mini"},
            {"id": "ghost", "source": "asset", "path": "/home/u/models/hf/Deleted"},
        ]}
        launcher = {"id": "inkling2-mini", "loadable": True, "model_dir": "/models/hf/Inkling-2-Mini",
                    "attached": [{"path": "/home/u/models/hf/Inkling-2-Mini", "size_gb": 27.4}], "attached_gb": 27.4}
        merged = core.merge_registry(cached, {"launchers": [launcher], "assets": []})
        ids = [m["id"] for m in merged["models"]]
        self.assertNotIn("inkling-2-mini", ids)          # folded into the launcher
        self.assertIn("ghost", ids)                      # a genuinely missing download stays visible
        self.assertTrue(next(m for m in merged["models"] if m["id"] == "ghost")["missing"])

    def test_temperature_is_a_card_setting_with_a_sane_range(self):
        self.assertEqual(core.validate_overrides(temperature=0.3), {"TEMPERATURE": "0.3"})
        self.assertEqual(core.validate_overrides(temperature="1"), {"TEMPERATURE": "1"})
        for bad in (-0.1, 2.1, "hot"):
            with self.assertRaises(ValueError):
                core.validate_overrides(temperature=bad)

    def test_a_pinned_temperature_reaches_the_serving_recipe(self):
        recipe = {"serving": {"CONTEXT": "262144", "PARALLEL": "5", "TEMPERATURE": "1.0"}}
        eff = core.effective_recipe(recipe, {"TEMPERATURE": "0.2"})
        self.assertEqual(eff["serving"]["TEMPERATURE"], "0.2")
        self.assertEqual(core.effective_shape(recipe, {"TEMPERATURE": "0.2"})["temperature"], 0.2)

    def test_a_pinned_temperature_is_shown_on_the_card(self):
        # Without this the box (and the chat, which reads it) kept showing the recipe's value.
        page = pathlib.Path("static/index.html").read_text()
        self.assertIn("TEMPERATURE: eff.temperature != null ? String(eff.temperature) : base.TEMPERATURE", page)

    def test_the_reload_button_notices_a_stream_change_too(self):
        # It compared only the window, so 1 -> 2 streams still read "Apply & reload".
        page = pathlib.Path("static/index.html").read_text()
        self.assertIn("m.batch_size", page)
        self.assertIn("parDiffers", page)
        runtime = pathlib.Path("runtime.py").read_text()
        self.assertIn('entry["batch_size"] = (healths.get(port) or {}).get("max_batch_size")', runtime)

    def test_loading_a_model_still_evicts_the_other(self):
        # One model at a time is Jose's rule: both launchers want 8888.
        models = [{"id": "a", "container": "a-tf", "loadable": True},
                  {"id": "b", "container": "b-tf", "loadable": True}]
        steps = core.load_plan(models, "b", {"a-tf"})
        self.assertEqual([(s["action"], s["model"]) for s in steps], [("eject", "a"), ("load", "b")])

    def test_the_agent_backend_flag_is_exclusive_and_survives_a_scan(self):
        cached = {"models": [
            {"id": "inkling2-mini", "source": "repo", "loadable": True},
            {"id": "qwen38-flash-next", "source": "repo", "loadable": True, "hermes_backend": True},
        ]}
        discovered = {"launchers": [{"id": "inkling2-mini", "loadable": True},
                                    {"id": "qwen38-flash-next", "loadable": True}],
                      "assets": [], "recipes": []}
        once = core.merge_registry(cached, discovered)
        # a rescan keeps the flag the user set
        again = core.merge_registry(once, discovered)
        flags = {m["id"]: m.get("hermes_backend") for m in again["models"]}
        self.assertTrue(flags["qwen38-flash-next"])
        self.assertFalse(flags["inkling2-mini"])

    def test_the_page_offers_the_backend_flag_and_guards_eject(self):
        page = pathlib.Path("static/index.html").read_text()
        self.assertIn("/api/models/${id}/hermes", page)
        self.assertIn("Eject anyway?", page)
        self.assertIn('data-guard=', page)

    def test_a_deleted_download_does_not_linger_in_the_registry(self):
        # Jose deleted the TTS stubs; the rows stayed behind because merge only marked them missing.
        import tempfile
        live = os.path.join(tempfile.mkdtemp(), "weights")
        os.makedirs(live)
        cached = {"models": [
            {"id": "inkling2-mini", "source": "repo", "loadable": True},
            {"id": "tts-stub", "source": "asset", "kind": "empty", "path": "/nonexistent/tts"},
            {"id": "tokenizer", "source": "asset", "kind": "other", "path": "/nonexistent/tok"},
            {"id": "gone-chat", "source": "asset", "kind": "chat", "path": "/nonexistent/chat"},
            {"id": "live-voice", "source": "asset", "kind": "audio", "path": live},
        ]}
        out = core.merge_registry(cached, {"launchers": [], "assets": [], "recipes": []})
        ids = [m["id"] for m in out["models"]]
        self.assertNotIn("tts-stub", ids)
        self.assertNotIn("tokenizer", ids)
        self.assertIn("inkling2-mini", ids)          # a launcher that vanished is a warning
        self.assertIn("gone-chat", ids)              # chat weights that vanished are a warning too
        self.assertTrue([m for m in out["models"] if m["id"] == "gone-chat"][0]["missing"])

    def test_voice_and_stub_downloads_never_reach_the_page(self):
        # "Also on disk — not chat models" listed TTS stubs the panel cannot serve; Jose killed the line.
        models = [
            {"id": "inkling2-mini", "loadable": True},
            {"id": "qwen-chat-download", "loadable": False, "kind": "chat"},
            {"id": "qwen-tts", "loadable": False, "kind": "audio"},
            {"id": "stub", "loadable": False, "kind": "empty"},
            {"id": "embed", "loadable": False, "kind": "other"},
            {"id": "gone-chat", "loadable": False, "kind": "chat", "missing": True},
        ]
        kept = [m["id"] for m in core.visible_models(models)]
        self.assertEqual(kept, ["inkling2-mini", "qwen-chat-download", "gone-chat"])
        page = pathlib.Path("static/index.html").read_text()
        self.assertNotIn("not chat models", page)
        self.assertNotIn('class="others"', page)

    def test_a_click_selects_the_value_so_typing_replaces_it(self):
        # Without this a click lands a caret and "512" + "128" = "512128", which validation rejects.
        page = pathlib.Path("static/index.html").read_text()
        self.assertIn('addEventListener("focusin"', page)
        # a rebuild must never happen under the caret, even when the signature changed
        self.assertIn("if (editingACard()) { renderChrome(); return; }", page)
        self.assertIn("box.select()", page)
        # `select()` is a no-op on type=number, so the boxes must not be number inputs
        self.assertNotIn('type="number"', page)
        self.assertIn('type="text" inputmode="numeric"', page)
        self.assertIn('data-max="512"', page)

    def test_the_card_has_no_recipe_dropdown(self):
        # The recipes are the stored defaults now; the ctx / streams / temp boxes are the interface.
        page = pathlib.Path("static/index.html").read_text()
        self.assertNotIn("data-recipe", page)
        self.assertNotIn("made for another model", page)
        for box in ("data-ctx", "data-par", "data-temp"):
            self.assertIn(box, page)

    def test_the_page_script_parses(self):
        # A half-finished edit once left orphan statements after a listener; node catches it.
        import shutil, subprocess, tempfile
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        page = pathlib.Path("static/index.html").read_text()
        js = page[page.index("<script>") + 8:page.rindex("</script>")]
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as fh:
            fh.write(js)
            path = fh.name
        out = subprocess.run([node, "--check", path], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr[-500:])

    def test_a_card_is_not_rebuilt_while_you_are_typing_in_it(self):
        # The 1.5 s state poll rewrote every card, so a half-typed ctx/streams value vanished and
        # the boxes behaved as read-only.
        page = pathlib.Path("static/index.html").read_text()
        self.assertIn("function editingACard()", page)
        self.assertIn("if (cardsSignature(chat) === cardSig)", page)
        self.assertIn("cardSig = cardsSignature(chat)", page)
        self.assertIn('e.target.closest("#models input.knob")', page)   # Enter commits

    def test_the_gpu_gauge_keeps_a_burst_and_admits_idle(self):
        page = pathlib.Path("static/index.html").read_text()
        self.assertIn("rollPeak", page)              # a 2 s generation is over before the next poll
        self.assertIn('"idle"', page)                # a 0% bar is invisible; say it instead
        self.assertIn("setInterval(loadSystem, 1500)", page)

    def test_the_temperature_box_has_its_own_change_handler(self):
        # A temp-only edit used to fall through every branch: the guard tested ctx/streams only.
        page = pathlib.Path("static/index.html").read_text()
        self.assertIn('const tempIn = ev.target.closest("input[data-temp]");', page)
        self.assertIn("if (ctxIn || parIn || tempIn)", page)
        self.assertIn("box.dataset.temp", page)

    def test_the_chat_bar_no_longer_carries_a_token_cap(self):
        # 4096 tok was neither the recipe's cap (32768) nor the reply's real limit
        page = pathlib.Path("static/index.html").read_text()
        self.assertNotIn("maxtok", page)
        self.assertNotIn("4096 tok", page)
        self.assertIn("data-temp=", page)

    def test_ram_comes_from_meminfo_and_excludes_the_page_cache(self):
        text = "MemTotal:       127532972 kB\nMemFree:        70216060 kB\nMemAvailable:   86918948 kB\nCached: 16430716 kB\n"
        mem = core.parse_meminfo(text)
        self.assertEqual(mem["total"], 127532972 * 1024)
        self.assertEqual(mem["available"], 86918948 * 1024)
        g = core.gauges(mem, core.parse_nvidia_smi("NVIDIA GB10, [N/A], [N/A], [N/A], 0 %, 43, 11.24 W"))
        self.assertEqual(g["ram"]["total_gb"], 130.6)    # 127532972 kB = 121.6 GiB = 130.6 GB
        self.assertEqual(g["ram"]["used_gb"], 41.6)      # total - available, not total - free
        self.assertEqual(g["ram"]["pct"], 31.8)

    def test_a_unified_gpu_reports_no_memory_of_its_own(self):
        # GB10: nvidia-smi answers [N/A] for memory because the GPU draws from the same pool
        gpu = core.parse_nvidia_smi("NVIDIA GB10, [N/A], [N/A], [N/A], 0 %, 43, 11.24 W")
        self.assertTrue(gpu["unified"])
        self.assertEqual(gpu["util_pct"], 0.0)
        self.assertEqual(gpu["temp_c"], 43.0)
        self.assertAlmostEqual(gpu["power_w"], 11.24)
        g = core.gauges({"total": 100, "available": 50}, gpu, {"memory": {"active": 35329327152}, "live": {"connections": 2}})
        self.assertIsNone(g["gpu"]["pct"])              # no invented percentage
        self.assertEqual(g["model"]["resident_gb"], 35.3)
        self.assertEqual(g["model"]["connections"], 2)

    def test_gpu_work_is_reported_even_when_no_memory_number_exists(self):
        # The box answers 96 % util / 33 W while it generates and 0 % when idle; the page has to
        # be able to say "busy" without a GPU-memory figure.
        gpu = core.parse_nvidia_smi("NVIDIA GB10, [N/A], [N/A], [N/A], 96 %, 49, 33.54 W, 0 %")
        self.assertEqual(gpu["util_pct"], 96.0)
        self.assertEqual(gpu["mem_util_pct"], 0.0)
        g = core.gauges({"total": 100, "available": 50}, gpu, {"live": {"decode_tokens_per_second": 71.2}})
        self.assertTrue(g["gpu"]["busy"])
        idle = core.gauges({"total": 100, "available": 50},
                           core.parse_nvidia_smi("NVIDIA GB10, [N/A], [N/A], [N/A], 0 %, 43, 11.22 W, 0 %"))
        self.assertFalse(idle["gpu"]["busy"])

    def test_a_gpu_with_real_memory_gets_a_percentage(self):
        gpu = core.parse_nvidia_smi("NVIDIA H100, 81559 MiB, 20480 MiB, 61079 MiB, 87 %, 71, 412.5 W")
        g = core.gauges({"total": 100, "available": 50}, gpu)
        self.assertFalse(gpu["unified"])
        self.assertEqual(g["gpu"]["pct"], 25.1)

    def test_a_reload_shows_it_is_stopping_before_it_says_warming_up(self):
        # start.sh restart stops first; reporting "warming up" from a stop line would lie
        job = {"action": "reload", "model": "inkling2-mini", "state": "running",
               "lines": ["[start.sh] stopping inkling2-mini-tf"], "elapsed": 2}
        p = core.job_progress(job, container_running=True, health=None, served=0)
        self.assertEqual(p["label"], "stopping the current instance")
        self.assertLess(p["percent"], 20)

    def test_a_reload_ignores_the_instance_it_is_replacing(self):
        # The old container answers /health right up to the moment it stops; reporting "ready"
        # off that made a reload show 100% within two seconds.
        job = {"action": "reload", "model": "inkling2-mini", "state": "running",
               "lines": ["[start.sh] stopping inkling2-mini-tf"], "elapsed": 2}
        p = core.job_progress(job, container_running=True, health={"status": "ok"}, served=1)
        self.assertNotEqual(p["label"], "ready")
        self.assertLess(p["percent"], 50)
        # once the launch is in the log the normal ladder takes over
        job["lines"].append("[start.sh] docker run --name inkling2-mini-tf ...")
        p2 = core.job_progress(job, container_running=True, health={"status": "ok"}, served=1, peak_percent=p["percent"])
        self.assertEqual(p2["label"], "ready")

    def test_a_recipe_only_shows_on_the_model_it_was_measured_on(self):
        # The dropdown offered all seven recipes on both cards, Inkling 500k shapes included on Qwen's.
        doc = json.loads(pathlib.Path("recipes.json").read_text())
        ink = [r["id"] for r in core.recipes_for(doc, "inkling2-mini")]
        qwen = [r["id"] for r in core.recipes_for(doc, "qwen38-flash-next")]
        self.assertIn("inkling-max", ink)
        self.assertNotIn("inkling-max", qwen)
        self.assertNotIn("mia", ink)
        self.assertIn("stock", ink)          # generic recipes stay on every card
        self.assertIn("stock", qwen)

    def test_every_shipped_recipe_says_which_model_it_fits(self):
        doc = json.loads(pathlib.Path("recipes.json").read_text())
        for r in doc["recipes"]:
            self.assertIn("applies_to", r, r["id"])
            self.assertTrue(r["applies_to"], r["id"])
        ids = {m["id"] for m in json.loads(pathlib.Path("models.json").read_text())["models"]}
        for r in doc["recipes"]:
            for target in r["applies_to"]:
                self.assertTrue(target == "*" or target in ids, f"{r['id']} points at unknown model {target}")

    def test_a_new_model_does_not_inherit_a_recipe_from_another_one(self):
        # default_recipe is `mia` (Qwen); an unbound Inkling card must not quietly take it.
        doc = json.loads(pathlib.Path("recipes.json").read_text())
        self.assertEqual(core.default_recipe_id(doc, "qwen38-flash-next"), "mia")
        pick = core.default_recipe_id(doc, "inkling2-mini")
        self.assertNotEqual(pick, "mia")
        self.assertIn(pick, [r["id"] for r in core.recipes_for(doc, "inkling2-mini")])

    def test_the_standalone_page_opens_with_a_host_already_wired(self):
        # Opened as a file, the page used to have no host and nothing worked until a URL was typed.
        page = pathlib.Path("static/index.html").read_text()
        # the default hosts are the user's own, so they must never be hard-coded in the repo
        self.assertIn("const DEFAULT_HOSTS = Array.isArray(window.TF_DEFAULT_HOSTS)", page)
        # no literal LAN or tailnet address may live in the page (regex, not the address itself)
        self.assertNotRegex(page, r"\b(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b"
                                  r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}")
        self.assertIn("DEFAULT_HOSTS.concat(", page)
        # the header label used to be overwritten with location.host, which is empty for a local file
        self.assertIn('$("#host").textContent = base() || location.host', page)
        self.assertNotIn('$("#host").textContent = location.host;', page)

    def test_the_window_ceiling_is_512k(self):
        # 1048576 was refused by the engine and 1047552 started but cannot serve; 512k is the real limit.
        self.assertEqual(core.CTX_MAX, 524288)
        with self.assertRaises(ValueError):
            core.validate_overrides(context=1047552)
        with self.assertRaises(ValueError):
            core.validate_overrides(context=1048576)
        self.assertEqual(core.validate_overrides(context=524288), {"CONTEXT": "524288"})
        page = pathlib.Path("static/index.html").read_text()
        self.assertIn('data-max="512"', page)
        self.assertIn('"ctx (thousands of tokens)"', page)   # the box refuses more than 512 before it is sent

    def test_a_card_can_pin_its_own_window_and_streams(self):
        base = {"serving": {"CONTEXT": "262144", "PARALLEL": "8", "KV_DTYPE": "fp8"}}
        self.assertEqual(core.effective_shape(base, {"CONTEXT": "524288", "PARALLEL": "1"}),
                         {"context": 524288, "parallel": 1, "temperature": None})
        # the recipe itself must not be mutated by an override
        self.assertEqual(base["serving"]["CONTEXT"], "262144")

    def test_overrides_reach_start_sh(self):
        base = {"serving": {"CONTEXT": "262144", "PARALLEL": "8"}, "env": {"TF_INKLING2_ATTN_FP8": "1"}}
        eff = core.effective_recipe(base, {"CONTEXT": "524288", "PARALLEL": "2"})
        env = core.recipe_env(eff)
        self.assertEqual(env["CONTEXT"], "524288")
        self.assertEqual(env["PARALLEL"], "2")
        self.assertEqual(env["TF_INKLING2_ATTN_FP8"], "1")   # everything else survives

    def test_bad_overrides_are_refused_with_a_usable_message(self):
        for args in ({"parallel": 0}, {"parallel": 65}, {"context": 512}, {"context": 600000}, {"context": 2000000},
                     {"context": "lots"}, {"parallel": "many"}):
            with self.assertRaises(ValueError):
                core.validate_overrides(**args)
        self.assertEqual(core.validate_overrides(context=524288), {"CONTEXT": "524288"})

    def test_engine_counters_beat_a_bursty_stream(self):
        # The bug: a buffered answer measured client-side reported 2,188 tok/s and hid the truth.
        r = core.choose_rate(2188.8, {"tokens": 365, "tok_per_s": 78.4})
        self.assertEqual(r["tok_per_s"], 78.4)
        self.assertEqual(r["stream_tok_per_s"], 2188.8)
        self.assertIn("burst", r["speed_source"])

    def test_panel_default_reply_budget_fits_a_thinking_model(self):
        # 512 ran out inside the model's reasoning. The budget now lives on the server only:
        # the page sends no max_tokens, so there is one number to change instead of two.
        import inspect, runtime
        self.assertEqual(inspect.signature(runtime.Runtime.chat_stream).parameters["max_tokens"].default, 4096)
        page = pathlib.Path("static/index.html").read_text()
        self.assertNotIn("max_tokens:", page)          # nothing in the request body
        self.assertNotIn("maxtok", page)               # and no select for it
        self.assertIn('int(body.get("max_tokens") or 4096)', pathlib.Path("app.py").read_text())

    def test_stream_rate_stands_when_counters_did_not_move(self):
        r = core.choose_rate(41.2, {})
        self.assertEqual(r["tok_per_s"], 41.2)
        self.assertEqual(r["speed_source"], "measured on the stream")

    def test_engine_counters_quietly_win_when_they_agree(self):
        r = core.choose_rate(79.0, {"tokens": 365, "tok_per_s": 78.4})
        self.assertEqual(r["tok_per_s"], 78.4)
        self.assertEqual(r["speed_source"], "engine counters")

    def test_mia_recipe_reaches_start_sh(self):
        env = core.recipe_env(self.by_id["mia"])
        self.assertEqual(env["CONTEXT"], "262144")
        self.assertEqual(env["PARALLEL"], "5")
        self.assertEqual(env["KV_DTYPE"], "fp8")
        # no duplicated serve flags: start.sh derives the vision limits from the env keys
        self.assertEqual(core.recipe_args(self.by_id["mia"]), [])
        self.assertEqual(env["TENSORFOLD_MAX_IMAGES"], "50")
        self.assertEqual(env["MAX_VIDEOS"], "4")


if __name__ == "__main__":
    unittest.main()
