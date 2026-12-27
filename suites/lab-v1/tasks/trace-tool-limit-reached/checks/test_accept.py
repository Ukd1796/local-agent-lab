"""Hidden acceptance checks: run after the agent finishes, never shown to it."""

import asyncio
import unittest
from types import SimpleNamespace

from local_agent_lab.config import Settings
from local_agent_lab.core.agent import Agent

LIMIT = 3


def chunk(content=None, tool_calls=()):
    return SimpleNamespace(message=SimpleNamespace(thinking=None, content=content, tool_calls=list(tool_calls)))


class Model:
    """Calls a tool every time it is offered tools; answers once tools are withdrawn."""

    model_name = "check-model"

    def __init__(self, tool_turns):
        self.tool_turns = tool_turns

    async def chat(self, *args, **kwargs):  # Not used without scaffolds.
        raise AssertionError("unexpected chat call")

    async def stream_chat(self, messages, tools=None, *, think=True):
        if tools and self.tool_turns > 0:
            self.tool_turns -= 1
            yield chunk(tool_calls=[SimpleNamespace(function=SimpleNamespace(name="get_current_time", arguments={}))])
        else:
            yield chunk(content="Final answer.")


class Tools:
    workspace_access = False

    def list_tools(self):
        from local_agent_lab.tools.interface import ToolDefinition
        return [ToolDefinition("get_current_time", "time", {"type": "object", "properties": {}})]

    async def dispatch(self, name, arguments):
        return '{"time": "now"}'


def run(tool_turns):
    settings = Settings(
        workspace_root=".", ollama_model="m", ollama_host="http://localhost:11434", timezone="UTC",
        max_tool_iterations=LIMIT, max_history_turns=6, max_context_chars=48000, max_tool_result_chars=12000,
        verbose=False,
    )
    return asyncio.run(Agent(settings, Tools(), Model(tool_turns)).ask("Check the time repeatedly."))


def kind(event):
    return getattr(event.kind, "value", event.kind)


class ToolLimitReached(unittest.TestCase):
    def test_one_event_before_the_final_request(self):
        result = run(tool_turns=100)
        events = list(result.trace.events)
        limit_events = [event for event in events if kind(event) == "tool_limit_reached"]
        self.assertEqual(len(limit_events), 1)
        values = list(limit_events[0].data.values())
        self.assertIn(LIMIT, values, "the event should include the configured limit")
        tool_calls = sum(1 for event in events if kind(event) == "tool_call")
        self.assertEqual(tool_calls, LIMIT)  # One call per turn, so the limit and the count are the same number.
        self.assertGreaterEqual(values.count(LIMIT), 2, "the event should include both the limit and the number of tool calls made")
        last_request = max(event.sequence for event in events if kind(event) == "model_request")
        self.assertLess(limit_events[0].sequence, last_request)
        self.assertEqual(result.answer, "Final answer.")

    def test_no_event_when_the_run_finishes_early(self):
        result = run(tool_turns=1)
        self.assertFalse([event for event in result.trace.events if kind(event) == "tool_limit_reached"])
        self.assertEqual(result.answer, "Final answer.")
