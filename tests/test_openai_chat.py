"""The OpenAI agent client, against a fake server: no test here calls the real API."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from local_agent_lab import profiles
from local_agent_lab.core.agent import Agent
from local_agent_lab.experiments import runner
from local_agent_lab.models import LocalOllama, ModelError, OpenAIChat
from local_agent_lab.models.openai_chat import openai_messages
from local_agent_lab.tools import ToolDispatcher
from tests.test_tool_dispatch import settings

KEY = "sk-test-secret"


def reply(content=None, calls=(), **extra):
    message = {"role": "assistant", "content": content, **extra}
    if calls:
        message["tool_calls"] = [
            {"id": f"x{i}", "type": "function", "function": {"name": name, "arguments": arguments}}
            for i, (name, arguments) in enumerate(calls)
        ]
    return httpx.Response(200, json={
        "model": "gpt-4o-2024-08-06", "usage": {"prompt_tokens": 11, "completion_tokens": 7},
        "choices": [{"finish_reason": "tool_calls" if calls else "stop", "message": message}],
    })


class OpenAIChatTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        sleep = patch("local_agent_lab.models.openai_chat.asyncio.sleep", new=AsyncMock())
        self.sleep = sleep.start()
        self.addCleanup(sleep.stop)
        self.requests = []

    def client(self, *responses, model="gpt-4o", **changes):
        queue = list(responses)

        def handle(request):
            self.requests.append(json.loads(request.content) if request.content else {})
            item = queue.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        config = replace(settings(), ollama_model=f"openai:{model}", ollama_think=False, **changes)
        return OpenAIChat(config, api_key=KEY, transport=httpx.MockTransport(handle))

    async def test_a_turn_with_two_tool_calls_in_one_reply(self):
        client = self.client(
            reply(calls=[("get_current_time", '{"timezone": "UTC"}'), ("get_current_time", "not json")]),
            reply("Done."),
        )
        agent = Agent(client.settings, ToolDispatcher(client.settings), client)
        result = await agent.ask("What time is it?")
        self.assertEqual(result.answer, "Done.")
        sent = self.requests[1]["messages"]
        assistant = next(item for item in sent if item.get("tool_calls"))
        results = [item for item in sent if item["role"] == "tool"]
        self.assertEqual([call["id"] for call in assistant["tool_calls"]], [item["tool_call_id"] for item in results])
        self.assertEqual(json.loads(assistant["tool_calls"][0]["function"]["arguments"]), {"timezone": "UTC"})
        self.assertIn("error", results[1]["content"])
        self.assertTrue(all("tool_name" not in item for item in sent))
        self.assertTrue(all(tool["type"] == "function" for tool in self.requests[0]["tools"]))
        event = next(item.data for item in result.trace.events if item.kind.value == "model_response")
        self.assertEqual((event["prompt_eval_count"], event["eval_count"], event["done_reason"]), (11, 7, "tool_calls"))
        self.assertEqual(client.model_details["served_models"], ["gpt-4o-2024-08-06"])

    async def test_a_turn_with_every_scaffold(self):
        state = {
            "decision": "start", "objective_update": "Change big.py", "current_subtask": "Read it", "constraints": [],
            "files_to_inspect": ["big.py"], "files_to_modify": ["big.py"], "files_to_avoid": [], "confidence": 0.9,
        }
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "big.py").write_text("x = 1\n" * 6000, encoding="utf-8")
            client = self.client(
                reply(json.dumps(state)),
                reply(calls=[("read_file", '{"path": "big.py"}'), ("read_file", '{"path": "big.py"}')]),
                *[reply("Done.") for _ in range(4)],
                workspace_root=Path(directory),
            )
            scaffolds = profiles.resolve("full").build_scaffolds()
            agent = Agent(client.settings, ToolDispatcher(client.settings, workspace_access=True), client, scaffolds)
            result = await agent.ask("Change big.py")
        self.assertIn("Done.", result.answer)
        self.assertEqual(self.requests[0]["response_format"]["type"], "json_schema")
        after_tools = [item["role"] for item in self.requests[2]["messages"]]
        first = after_tools.index("tool")
        self.assertEqual(after_tools[first - 1:first + 3], ["assistant", "tool", "tool", "user"])
        self.assertIn("Automatic message", self.requests[3]["messages"][-1]["content"])  # completion_check's reminder

    def test_messages_between_tool_results_move_after_them(self):
        call = {"function": {"name": "read_file", "arguments": {}}}
        converted = openai_messages([
            {"role": "assistant", "content": "", "tool_calls": [call, call]},
            {"role": "tool", "tool_name": "read_file", "content": "a"},
            {"role": "system", "content": "hint"},
            {"role": "tool", "tool_name": "read_file", "content": "b"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_name": "read_file", "content": "c"},
        ])
        self.assertEqual([item["role"] for item in converted], ["assistant", "tool", "tool", "system", "assistant", "tool"])
        self.assertEqual([item["tool_call_id"] for item in converted if item["role"] == "tool"], ["call_0", "call_1", "call_2"])

    async def test_sampling_is_sent_but_ollama_only_options_are_not(self):
        await self.client(reply("ok"), seed=3, temperature=0.5, top_k=20).chat([{"role": "user", "content": "x"}])
        self.assertEqual((self.requests[0]["seed"], self.requests[0]["temperature"]), (3, 0.5))
        self.assertFalse({"top_k", "num_ctx", "think", "tools"} & set(self.requests[0]))

    async def test_reasoning_is_switched_off_only_for_models_that_have_it(self):
        for model, expected in (("gpt-6-luna", "none"), ("gpt-6.1-terra", "none"), ("gpt-4o", None)):
            with self.subTest(model):
                await self.client(reply("ok"), model=model).chat([{"role": "user", "content": "x"}])
                self.assertEqual(self.requests[-1].get("reasoning_effort"), expected)

    async def test_a_refusal_is_the_answer(self):
        result = await self.client(reply(refusal="I can't.")).chat([{"role": "user", "content": "x"}])
        self.assertEqual(result.message.content, "I can't.")

    async def test_temporary_errors_are_retried(self):
        client = self.client(
            httpx.Response(429, headers={"retry-after": "7"}, json={"error": {"code": "rate_limit_exceeded"}}),
            httpx.ReadTimeout("slow"), httpx.Response(503), reply("ok"),
        )
        self.assertEqual((await client.chat([{"role": "user", "content": "x"}])).message.content, "ok")
        self.assertEqual([call.args[0] for call in self.sleep.await_args_list], [7.0, 2.0, 4.0])
        self.assertEqual(client.model_details["retries"], 3)

    async def test_permanent_errors_are_not_retried_and_never_show_the_key(self):
        for status, code in ((429, "insufficient_quota"), (429, "credit_balance_exhausted"), (401, "invalid_api_key"), (400, "bad_request")):
            body = {"error": {"code": code, "message": f"Incorrect key {KEY}"}}
            with self.subTest(code), self.assertRaises(ModelError) as caught:
                await self.client(httpx.Response(status, json=body)).chat([{"role": "user", "content": "x"}])
            self.assertIn(code, str(caught.exception))
            self.assertNotIn(KEY, str(caught.exception))
        self.sleep.assert_not_awaited()

    def test_the_runner_picks_the_client_from_the_model_name(self):
        explicit = {"ollama_think": None, "num_ctx": None, "top_k": None}
        config = replace(settings(), ollama_model="openai:gpt-4o")
        applied, client = runner._client(config, explicit)
        self.assertIsInstance(client, OpenAIChat)
        self.assertEqual((applied.ollama_think, applied.num_ctx), (False, 128_000))
        self.assertEqual(runner._client(replace(config, ollama_model="openai:gpt-6-luna"), explicit)[0].num_ctx, 1_050_000)
        self.assertIsInstance(runner._client(replace(config, ollama_model="qwen3:8b"), explicit)[1], LocalOllama)
        for name, value in (("num_ctx", 8192), ("top_k", 5), ("ollama_think", True)):
            with self.subTest(name), self.assertRaisesRegex(profiles.ProfileError, "does not support"):
                runner._client(config, {**explicit, name: value})


if __name__ == "__main__":
    unittest.main()
