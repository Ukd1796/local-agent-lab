"""Empty model replies are retried with another seed; reads cut by the harness record what was seen."""

import json
import unittest
from dataclasses import replace

from local_agent_lab.core.agent import Agent
from local_agent_lab.core.runtime import EMPTY_REPLY_SEED_STEP, Runtime
from tests.test_tool_dispatch import FakeDispatcher, FakeOllama, response, settings


class SeededFake(FakeOllama):
    def __init__(self, answers):
        super().__init__(answers)
        self.seed, self.seeds_used = 3, []

    def set_seed(self, seed):
        self.seed = seed

    async def stream_chat(self, messages, tools=None, *, think=True):
        self.seeds_used.append(self.seed)
        async for chunk in super().stream_chat(messages, tools, think=think):
            yield chunk


class EmptyReplyTests(unittest.IsolatedAsyncioTestCase):
    async def ask(self, answers):
        model = SeededFake([response(text) for text in answers])
        agent = Agent(replace(settings(), seed=3), FakeDispatcher(), model)
        turn = await agent.ask("Say hi.")
        replies = [event.data for event in turn.trace.events if event.kind.value == "model_response"
                   and event.data["stage"] == "answer_generation"]
        return model, turn, replies

    async def test_an_empty_reply_is_retried_with_another_seed_which_is_then_restored(self):
        model, turn, replies = await self.ask(["", "Hi."])
        self.assertEqual(turn.answer, "Hi.")
        self.assertEqual(model.seeds_used, [3, 3 + EMPTY_REPLY_SEED_STEP])
        self.assertEqual(model.seed, 3)
        self.assertEqual([(item["empty_reply"], item["empty_reply_retry"]) for item in replies], [(True, 0), (False, 1)])
        self.assertEqual(model.calls[0]["messages"], model.calls[1]["messages"])

    async def test_it_gives_up_after_two_retries(self):
        model, turn, replies = await self.ask(["", " ", ""])
        self.assertIn("empty response", turn.answer)
        self.assertEqual(len(replies), 3)


class LinesSeenTests(unittest.TestCase):
    def test_a_cut_read_reports_the_last_whole_line_that_reached_the_model(self):
        runtime = Runtime(replace(settings(), max_tool_result_chars=500), None, None)
        content = "".join(f"line {number}\n" for number in range(1, 201))
        cut = runtime._tool_result_for_model(json.dumps({"path": "a.py", "start_line": 11, "content": content}))
        last = Runtime._last_line_seen(cut)
        self.assertIn(f"line {last - 10}\\n", cut)
        # The line at the cut may be incomplete, so it does not count as seen.
        self.assertNotIn(f"line {last - 10 + 2}\\n", cut)
        self.assertIsNone(Runtime._last_line_seen(json.dumps({"path": "a.py", "content": "x\n"})))


if __name__ == "__main__":
    unittest.main()
