# Scaffolds and profiles

local-agent-lab separates the **base harness** from **scaffolds**: optional pieces of help for the model
that can be switched on and off. A **profile** is a named setup (scaffolds, their options and harness
settings), usually tuned for one model. This lets you ask what each piece is worth for a given model, and
drop the ones a stronger model no longer needs.

## The base harness

With no scaffolds (the `minimal` profile) the agent provides:
- a generic system prompt and conversation history;
- the plain tools: web search, time, calculator, and the file tools when workspace access is granted;
- tool results bounded to `max_tool_result_chars`, the tool-call limit, and a final answer when the limit is
  reached;
- the trace, provenance and the `num_ctx` context window.

Everything else is a scaffold.

## Built-in scaffolds

Run `agent-lab scaffolds` for the current list with options.

| Scaffold | What it adds |
|---|---|
| `task_state` | A structured task ledger (objective, subtask, constraints, files to inspect/modify/avoid), updated by an extra model call each turn |
| `research_state` | A ledger of web-search candidate sources for the current objective |
| `workspace_evidence` | Workspace questions must read source first; the answer gets the inspected line ranges appended |
| `workspace_inventory` | A fresh file listing each turn |
| `overwrite_guard` | `write_file` won't replace an existing file unless `overwrite=true` |
| `compile_guard` | Rejects edits that would leave a Python file uncompilable |
| `edit_hints` | A failed `edit_file` error shows the matching lines or the closest block |
| `reading_strategy` | Guidance for focused reads, and a follow-up after every truncated result |
| `completion_check` | Sends the model back if it stops before changing the Task State `files_to_modify` (needs `task_state`) |
| `test_added_check` | An edit to a test target must add a test the runner will collect (needs `completion_check`) |

Each scaffold owns its prompt text, messages, tool-description sentences and trace fields. Turning one off
removes all of them.

## Profiles

Built in: `minimal` (the default, no scaffolds) and `full` (every scaffold; reproduces the harness as it was
before scaffolds were split out).

### Making your own

```bash
agent-lab profiles new qwen3-14b --from full --model qwen3:14b
```

This writes `profiles/qwen3-14b.toml`:

```toml
name = "qwen3-14b"
description = "Profile for qwen3:14b"
extends = "full"
models = ["qwen3:14b"]          # glob patterns work too: "qwen3:14b-*"
scaffolds = ["-research_state"] # "+name" adds, "-name" removes; plain names replace the inherited list

[settings]
num_ctx = "32k"
think = false
max_tool_iterations = 12

[scaffold_options.completion_check]
max_nudges = 3
```

A file is registered by being in a profile folder:
- the built-ins in `local_agent_lab/profiles/`;
- the project's `profiles/` folder;
- any folders named in `AGENT_LAB_PROFILES` (separated by `:` on macOS and Linux).

Commit your project profiles to share them.

**Settings:** `num_ctx`, `think`, `max_tool_iterations`, `max_history_turns`, `max_context_chars`,
`max_tool_result_chars`.

**Which profile is used:**
1. `--profile NAME`, if given;
2. otherwise, the profile whose `models` pattern matches the model;
3. otherwise, `minimal`.

Two profiles matching the same model is an error, so choose with `--profile`.

**Precedence for settings:** command-line flags (`--num-ctx`, `--think`), then the profile's `[settings]`,
then `.env` and the defaults.

```bash
agent-lab profiles                      # list profiles, their models and scaffolds
agent-lab profiles show qwen3-14b       # the fully resolved profile
agent-lab --profile full --scaffolds -research_state          # chat
agent-lab experiment --task-id research-state-malformed-results --models qwen3:14b   # uses qwen3-14b
```

Every trace's `run_context.harness` and every experiment `report.json` record:
- the profile (name, source, `extends` chain, resolved scaffolds, settings, options and a fingerprint);
- how it was selected (`flag`, `model:<name>` or `default`).

## Measuring a scaffold

Change one thing at a time, and repeat. Local models are not deterministic.

```bash
agent-lab experiment --task-id research-state-malformed-results --models qwen3:8b --profile full
agent-lab experiment --task-id research-state-malformed-results --models qwen3:8b --profile full --scaffolds -completion_check
```

## Writing a scaffold

Subclass `Scaffold` (`local_agent_lab/scaffolds/base.py`), override only the hooks you need, and add the
class to `REGISTRY` in `local_agent_lab/scaffolds/registry.py`. Its position there is the order its hooks run
in.

| Hook | When it runs | Typical use |
|---|---|---|
| `prompt_fragments(settings)` | building the system prompt | add a bullet to the `workspace` or `implementation` section |
| `start_turn(ctx)` | before the first model call | add messages, publish `ctx.state`, or `ctx.end_turn(answer)` |
| `before_tool(ctx, call)` | before a tool runs | return a result to block or replace the call |
| `after_tool(ctx, call)` | after a tool runs | observe it, rewrite `call.result`, or `ctx.queue_message(...)` |
| `check_final(ctx, draft, nudges)` | the model replied without tool calls | return a reminder to send the turn back |
| `finish_turn(ctx, answer)` | the turn ends normally | record a trace event or annotate the answer |
| `reset()` | the user resets the session | clear state kept across turns |

Options are keyword arguments to `__init__` with defaults. Profiles set them in `[scaffold_options.<name>]`,
and unknown options are rejected. Scaffolds share data only through `ctx.state`; for example, `task_state`
publishes `files_to_modify`. Declare a dependency with `requires = ("task_state",)`.

A minimal example, a scaffold that reminds the model to run tests after editing:

```python
class RunTestsReminderScaffold(Scaffold):
    name = "run_tests_reminder"
    summary = "Reminds the model once to run a relevant check after it edits a file."

    def __init__(self, max_nudges: int = 1) -> None:
        self.max_nudges, self.used = max_nudges, 0

    async def start_turn(self, ctx):
        self.used = 0

    def check_final(self, ctx, draft, nudges_so_far):
        if ctx.modified_paths and self.used < self.max_nudges:
            self.used += 1
            ctx.trace.emit(TraceEventKind.COMPLETION_CHECK, status="nudged", reason="run_tests")
            return "You changed files but did not run a check. Run a relevant test before answering."
        return None
```

Add tests for it alone, and check that with the scaffold off nothing of it remains: no prompt text, no
messages and no trace fields. `tests/test_golden_behaviour.py` checks that the `full` profile still reproduces
the recorded behaviour. Re-record it with `UPDATE_GOLDEN=1` only for an intended change.
