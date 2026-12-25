from __future__ import annotations

import os
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from local_agent_lab.config import NUM_CTX_PRESETS, load_settings, parse_num_ctx
from local_agent_lab.models.ollama import LocalOllama
from tests.test_tool_dispatch import settings


class FakeClient:
    def __init__(self, context_length: int | None = 40_960) -> None:
        self.context_length = context_length
        self.calls: list[dict] = []

    async def list(self):
        return SimpleNamespace(models=[SimpleNamespace(model="qwen3:8b", digest="sha256:abc")])

    async def show(self, model):
        info = {"qwen3.context_length": self.context_length} if self.context_length else {}
        return SimpleNamespace(modelinfo=info)

    async def chat(self, **options):
        self.calls.append(options)
        if options.get("stream"):
            async def chunks():
                yield SimpleNamespace(message=SimpleNamespace(content="hi"))
            return chunks()
        return SimpleNamespace(message=SimpleNamespace(content="{}"))


def model_with(client: FakeClient, num_ctx: int) -> LocalOllama:
    model = LocalOllama(replace(settings(), num_ctx=num_ctx))
    model.client = client
    return model


class ContextWindowTests(unittest.IsolatedAsyncioTestCase):
    def test_presets_and_exact_sizes_are_accepted(self):
        self.assertEqual({name: parse_num_ctx(name) for name in NUM_CTX_PRESETS}, NUM_CTX_PRESETS)
        self.assertEqual(parse_num_ctx("32K"), 32_768)
        self.assertEqual(parse_num_ctx("12000"), 12_000)

    def test_invalid_sizes_are_rejected_with_options(self):
        with self.assertRaisesRegex(ValueError, "4k, 8k, 16k, 32k, 40k"):
            parse_num_ctx("big")
        with self.assertRaisesRegex(ValueError, "between"):
            parse_num_ctx("100")

    def test_settings_default_and_env_override(self):
        with patch.dict(os.environ, {"OLLAMA_NUM_CTX": ""}, clear=False):
            os.environ.pop("OLLAMA_NUM_CTX")
            self.assertEqual(load_settings().num_ctx, 32_768)
        with patch.dict(os.environ, {"OLLAMA_NUM_CTX": "16k"}):
            self.assertEqual(load_settings().num_ctx, 16_384)

    async def test_every_ollama_call_sends_num_ctx(self):
        client = FakeClient()
        model = model_with(client, 16_384)

        await model.chat([{"role": "user", "content": "x"}], think=False, format={"type": "object"})
        async for _ in model.stream_chat([{"role": "user", "content": "x"}]):
            pass

        self.assertEqual([call["options"] for call in client.calls], [{"num_ctx": 16_384}] * 2)

    async def test_check_model_rejects_window_above_model_maximum(self):
        await model_with(FakeClient(40_960), 40_960).check_model()  # at the limit is fine
        with self.assertRaisesRegex(RuntimeError, "exceeds the 40960 tokens"):
            await model_with(FakeClient(40_960), 65_536).check_model()

    async def test_check_model_allows_any_window_when_maximum_is_unknown(self):
        model = model_with(FakeClient(None), 65_536)
        await model.check_model()
        self.assertIsNone(model.model_context_length)


if __name__ == "__main__":
    unittest.main()
