"""Experiments: sampling options, seeds per repeat and attempt, resume and the summary (fake models)."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from local_agent_lab import profiles
from local_agent_lab.experiments import runner
from local_agent_lab.experiments.summary import summarize
from local_agent_lab.models import ModelError
from local_agent_lab.models.ollama import LocalOllama
from local_agent_lab.scaffolds.task_state import TASK_STATE_ERROR_MESSAGE
from tests.test_context_window import FakeClient
from tests.test_suites import FIXED, SuiteFixture, write
from tests.test_tool_dispatch import FakeDispatcher, FakeOllama, response, settings, tool_call


class SamplingTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_set_options_are_sent_and_the_seed_can_change(self):
        model = LocalOllama(replace(settings(), temperature=0.0, top_k=20))
        model.client = FakeClient()
        await model.chat([])
        model.set_seed(7)
        async for _ in model.stream_chat([]):
            pass
        base = {"num_ctx": 32_768, "temperature": 0.0, "top_k": 20}
        self.assertEqual([call["options"] for call in model.client.calls], [base, {**base, "seed": 7}])

    async def test_agent_seed_reaches_the_model_and_the_trace(self):
        from local_agent_lab.core.agent import Agent

        model = FakeOllama([response("Hi.")])
        seeds = []
        model.set_seed = seeds.append
        agent = Agent(settings(), FakeDispatcher(), model)
        agent.set_seed(5)
        result = await agent.ask("Say hi.")
        self.assertEqual(seeds, [5])
        self.assertEqual(result.trace.run_context["settings"]["seed"], 5)

    def test_profile_values_are_checked(self):
        checks = {name: profiles.SETTINGS[name][1] for name in ("temperature", "top_p", "top_k", "seed")}
        self.assertEqual((checks["temperature"](0.6), checks["seed"](3)), (0.6, 3))
        for name, value in (("temperature", 3), ("top_p", 1.5), ("top_k", 2.5), ("seed", -1), ("seed", True)):
            with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, "between"):
                checks[name](value)


class SummaryTests(unittest.TestCase):
    def test_errors_and_inconclusive_runs_are_counted_but_not_scored(self):
        results = [
            {"task_id": "a", "repeat": repeat, "status": status, "agent_seconds": seconds,
             "evaluator": {"runtime_metrics": {"tool_calls": 2}}}
            for repeat, status, seconds in ((1, "passed", 10), (2, "failed", 20), (3, "error", 1), (4, "inconclusive", 30))
        ]
        summary = summarize(results)
        self.assertEqual((summary["runs"], summary["pass_rate"]), (4, 0.5))
        self.assertEqual(summary["tasks"]["a"]["median_seconds"], 15)
        self.assertEqual(summary["pass_rate_by_repeat"], {"1": 1.0, "2": 0.0, "3": None, "4": None})


class FakeLocalOllama(FakeOllama):
    """Stands in for LocalOllama: fixes calc.py when the seed is odd, and logs each run's seed."""

    log: list[tuple[str, int]] = []
    digest = "sha256:one"
    fail_on_call: int | None = None

    def __init__(self, configured) -> None:
        super().__init__([])
        self.settings = configured
        self.model_digest, self.model_details = None, {"quantization": "Q4_K_M"}
        self.edited = False

    @property
    def model_name(self):
        return self.settings.ollama_model

    async def check_model(self):
        self.model_digest = self.digest

    async def server_version(self):
        return "1.2.3"

    async def load(self):
        return {"gpu_fraction": 1.0}

    def set_seed(self, seed):
        self.settings = replace(self.settings, seed=seed)
        self.edited = False
        self.log.append((self.model_name, seed))
        if self.fail_on_call is not None and len(self.log) >= self.fail_on_call:
            raise KeyboardInterrupt

    async def stream_chat(self, messages, tools=None, *, think=True):
        if self.settings.seed % 2 and not self.edited:
            self.edited = True
            call = tool_call("write_file", {"path": "calc.py", "content": FIXED, "overwrite": True})
            self.answers = iter([response(tool_calls=[call])])
        else:
            self.answers = iter([response("Done.")])
        async for chunk in super().stream_chat(messages, tools, think=think):
            yield chunk


class ExperimentTests(SuiteFixture):
    def setUp(self):
        super().setUp()
        FakeLocalOllama.log = []
        FakeLocalOllama.digest, FakeLocalOllama.fail_on_call = "sha256:one", None
        self.out = self.base / "runs"
        patcher = patch.object(runner, "LocalOllama", FakeLocalOllama)
        patcher.start()
        self.addCleanup(patcher.stop)

    def experiment(self, *argv: str) -> Path:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            runner.main(list(argv))
        return next(self.out.iterdir())

    def start(self, *extra: str) -> Path:
        return self.experiment("--suite", str(self.suite_root), "--task-id", "fix-add", "--models", "m",
                               "--output-dir", str(self.out), "--profile", "minimal,full", *extra)

    def comparison(self, root: Path) -> dict:
        return json.loads((root / "comparison.json").read_text(encoding="utf-8"))

    def test_setups_alternate_and_share_the_same_seeds(self):
        root = self.start("--repeats", "3", "--temperature", "0.6")
        self.assertEqual([seed for _, seed in FakeLocalOllama.log], [1, 1, 2, 2, 3, 3])
        comparison = self.comparison(root)
        self.assertEqual([item["profile"]["name"] for item in comparison["models"]], ["minimal", "full"])
        minimal = comparison["models"][0]
        self.assertEqual((minimal["summary"]["passed"], minimal["summary"]["failed"]), (2, 1))
        self.assertEqual(minimal["sampling"], {"temperature": 0.6, "seed": 1})
        self.assertEqual(comparison["environment"]["ollama_server"], "1.2.3")
        first = minimal["tasks"][0]
        trace = json.loads((root / first["run_dir"] / first["trace_path"]).read_text(encoding="utf-8"))
        self.assertEqual(trace["run_context"]["settings"]["seed"], 1)
        self.assertEqual(trace["run_context"]["harness"]["repeat"], 1)
        self.assertIn("2/3", (root / "summary.md").read_text(encoding="utf-8"))

    def test_an_interrupted_experiment_resumes_where_it_stopped(self):
        FakeLocalOllama.fail_on_call = 3
        with self.assertRaisesRegex(SystemExit, "--resume"):
            self.start("--repeats", "2", "--seed", "11")
        root = next(self.out.iterdir())
        self.assertEqual(sum(item["summary"]["runs"] for item in self.comparison(root)["models"]), 2)

        FakeLocalOllama.log, FakeLocalOllama.fail_on_call = [], None
        self.experiment("--resume", str(root))
        self.assertEqual([seed for _, seed in FakeLocalOllama.log], [12, 12])  # only the missing repeat
        self.assertEqual([item["summary"]["runs"] for item in self.comparison(root)["models"]], [2, 2])

    def test_resume_refuses_a_changed_model_and_extra_options(self):
        root = self.start()
        FakeLocalOllama.digest = "sha256:two"
        with self.assertRaisesRegex(SystemExit, "cannot resume.*setups"):
            self.experiment("--resume", str(root))
        with self.assertRaises(SystemExit):
            self.experiment("--resume", str(root), "--repeats", "9")

    def test_resume_retries_errors_and_repeated_errors_stop_the_experiment(self):
        with patch.object(FakeLocalOllama, "stream_chat", side_effect=RuntimeError("connection lost")):
            with self.assertRaisesRegex(SystemExit, "3 runs in a row"):
                self.start("--repeats", "5")
        root = next(self.out.iterdir())
        self.experiment("--resume", str(root))
        self.assertEqual([item["summary"]["error"] for item in self.comparison(root)["models"]], [0, 0])
        self.assertEqual([item["summary"]["runs"] for item in self.comparison(root)["models"]], [5, 5])

    def test_a_lost_connection_during_task_state_is_an_error_not_a_failure(self):
        with patch.object(FakeLocalOllama, "chat", side_effect=ModelError("connection lost")):
            root = self.start()
        minimal, full = self.comparison(root)["models"]
        self.assertEqual((minimal["summary"]["error"], full["summary"]["error"], full["summary"]["failed"]), (0, 1, 0))


class CredentialTests(SuiteFixture):
    def test_model_written_code_cannot_read_api_keys_from_its_environment(self):
        from local_agent_lab.suites.folder import run

        write(self.base / "show.py", "import os; print(sorted(os.environ))")
        hidden = {"OPENAI_API_KEY": "x", "TAVILY_API_KEY": "x", "GH_TOKEN": "x"}
        with patch.dict("os.environ", {**hidden, "KEEP_ME": "x"}):
            outputs = [
                runner._run_command("python show.py", self.base).output,
                run([sys.executable, "show.py"], self.base)[1],
            ]
        for output in outputs:
            self.assertIn("KEEP_ME", output)
            for name in hidden:
                self.assertNotIn(name, output)


class AttemptSeedTests(SuiteFixture):
    def test_each_attempt_gets_its_own_seed(self):
        import asyncio

        suite = self.suite()
        task = suite.task("fix-add")
        seeds = []

        class StubAgent:
            def reset(self):
                pass

            def set_seed(self, seed):
                seeds.append(seed)

            async def ask(self, prompt, on_event=None):
                return SimpleNamespace(answer=TASK_STATE_ERROR_MESSAGE, trace=None)

        workspace = suite.prepare(task, self.base / "run")
        result = asyncio.run(runner._run_task(suite, task, workspace, StubAgent(), self.base / "out", None, seed=2))
        step = runner.ATTEMPT_SEED_STEP
        self.assertEqual(seeds, [2, 2 + step, 2 + 2 * step])
        self.assertEqual((result["seed"], result["attempt_seed"], result["attempts"]), (2, 2 + 2 * step, 3))


if __name__ == "__main__":
    unittest.main()
