"""Concurrency tests for the registry file.

The console is a ThreadingHTTPServer: the page polls /api/state every 1.5 s while a click on
Load, a chat in flight and a second browser can all be hitting the same Console. These tests
pin down the failure that produced a 404 for a model that was visibly running: two threads
writing the registry at once, one renaming the other's half-written document into place, and
the next read silently falling back to an empty registry.

Run: python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import core  # noqa: E402
import runtime  # noqa: E402


def launcher(model_id: str = "inkling2-mini") -> dict:
    return {
        "id": model_id,
        "label": model_id,
        "container": f"{model_id}-tf",
        "port": 8888,
        "repo": f"/home/u/{model_id}",
        "image": "tensorfold:test",
        "source": "repo",
        "loadable": True,
        "attached": [],
        "configured": False,
    }


class RegistryTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "console"
        self.home = Path(self.tmp.name) / "home"
        self.root.mkdir()
        self.home.mkdir()
        (self.root / "recipes.json").write_text(json.dumps(
            {"recipes": [{"id": "mia", "label": "mia", "default": True}], "default_recipe": "mia"}))
        self.console = runtime.Console(self.root, self.home)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def read_registry(self) -> dict:
        return json.loads((self.root / "models.json").read_text())


class TestRegistryWrites(RegistryTestCase):
    def test_concurrent_saves_never_leave_a_half_written_file(self):
        self.console.registry = {"listen_port": 8899,
                                 "models": [launcher("a"), launcher("b")]}
        errors: list[BaseException] = []

        def save() -> None:
            try:
                for _ in range(10):
                    self.console.save_registry()
            except BaseException as exc:                        # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=save) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(errors, [])
        reg = self.read_registry()
        self.assertEqual([m["id"] for m in reg["models"]], ["a", "b"])
        # no temp file is left behind for the next writer to trip over
        self.assertEqual(sorted(p.name for p in self.root.glob("models.json*")), ["models.json"])

    def test_a_transient_bad_read_does_not_wipe_the_registry(self):
        self.console.registry = {"listen_port": 8899, "models": [launcher("a")]}
        self.console.save_registry()
        real_read = Path.read_text
        calls = {"n": 0}

        def flaky(path, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ValueError("unterminated document")        # what a mid-replace read looks like
            return real_read(path, *args, **kwargs)

        with mock.patch.object(Path, "read_text", flaky):
            reg = self.console._load_registry()
        self.assertEqual(calls["n"], 2)
        self.assertEqual([m["id"] for m in reg["models"]], ["a"])


class TestConcurrentRefresh(RegistryTestCase):
    def test_two_refreshes_at_once_keep_every_model(self):
        with mock.patch.object(core, "discover_repos", return_value=[launcher("inkling2-mini")]), \
             mock.patch.object(core, "discover_assets", return_value=[]), \
             mock.patch.object(core, "_dir_size_gb", return_value=1.0):
            results: list[list[str]] = []
            errors: list[BaseException] = []

            def scan() -> None:
                try:
                    results.append([m["id"] for m in self.console.refresh(force=True)["models"]])
                except BaseException as exc:                    # noqa: BLE001
                    errors.append(exc)

            threads = [threading.Thread(target=scan) for _ in range(6)]
            for t in threads:
                t.start()
            time.sleep(0.001)
            for t in threads:
                t.join()

            self.assertEqual(errors, [])
            for ids in results:
                self.assertIn("inkling2-mini", ids)
            self.assertEqual([m["id"] for m in self.read_registry()["models"]], ["inkling2-mini"])

    def test_a_pinned_window_survives_a_concurrent_poll(self):
        with mock.patch.object(core, "discover_repos", return_value=[launcher("inkling2-mini")]), \
             mock.patch.object(core, "discover_assets", return_value=[]), \
             mock.patch.object(core, "_dir_size_gb", return_value=1.0):
            self.console.refresh(force=True)
            self.console.set_overrides("inkling2-mini", context="524288", parallel="1")
            done = threading.Event()
            errors: list[BaseException] = []

            def poll() -> None:
                try:
                    while not done.is_set():
                        self.console.state()
                except BaseException as exc:                    # noqa: BLE001
                    errors.append(exc)

            poller = threading.Thread(target=poll)
            poller.start()
            try:
                for _ in range(15):
                    self.console.set_overrides("inkling2-mini", temperature="0.7")
                    self.console.set_hermes_backend("inkling2-mini", True)
            finally:
                done.set()
                poller.join()

            self.assertEqual(errors, [])
            model = next(m for m in self.read_registry()["models"] if m["id"] == "inkling2-mini")
            self.assertEqual(model["overrides"]["CONTEXT"], "524288")
            self.assertEqual(model["overrides"]["PARALLEL"], "1")
            self.assertTrue(model["hermes_backend"])


if __name__ == "__main__":
    unittest.main()
