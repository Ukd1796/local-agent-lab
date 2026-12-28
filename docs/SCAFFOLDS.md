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
| `insert_code` | An `insert_code` tool that adds whole functions, tests or classes after a named definition, and advice to use it when an edit that adds code fails |
| `repeated_edit_warning` | When the same edit fails twice, tells the model to stop resending it and why it fails |
| `test_agent` | Splits a request that needs code and tests: a code agent may change only code, then a test agent, with its own prompt and fresh context, may change only tests. The harness writes the handover: the request, the code change and example tests. A new test must fail on the original code. Both share the tool-call limit (needs `task_state`, `completion_check`, `test_added_check` and `tests_pass_check`) |
| `read_by_name` | `read_file` also takes the name of a function, class or test, and finds its file if no path is given. A long Python file comes back as imports and an outline, with one or two example tests if it is a test file. Replaces `find_function_or_method`; use it instead of `reading_strategy` |
| `read_before_edit` | The first edit to a file the model hasn't read is not applied: it gets the file, or its imports and outline, and can send the edit again |
| `check_imports` | Refuses an edit that adds an import of a package that isn't installed, or of a module or name the workspace doesn't have, and says where the name is defined |
| `insert_imports` | `insert_code` accepts imports and puts the missing ones at the top of the file; packages that aren't installed are refused (needs `insert_code`) |
| `clear_edit_errors` | Failed `edit_file` and `insert_code` errors name the cause and one next step (needs `edit_hints` and `insert_code`) |
| `unreadable_reply` | When a reply is still empty after its retries, tells the model its reply could not be read and asks for one smaller tool call |
| `reading_strategy` | Guidance for focused reads, and a follow-up after every truncated result |
| `completion_check` | Sends the model back if it stops before changing the Task State `files_to_modify` (needs `task_state`) |
| `test_added_check` | An edit to a test target must add a test the runner will collect (needs `completion_check`) |
| `tests_pass_check` | After edits, runs the suite's tests and sends new failures back to the model, up to twice (needs `completion_check`). Experiments only: it never runs code in a normal session's workspace |

Each scaffold owns its prompt text, messages, tool-description sentences and trace fields. Turning one off
removes all of them.

## Profiles

Built in:

- `minimal`: the default, no scaffolds.
- `full`: every general scaffold.
- `edit`: `full`, changed for editing code. It adds `read_by_name`, `read_before_edit`, `check_imports`,
  `insert_imports`, `clear_edit_errors` and `unreadable_reply`, and drops `reading_strategy`. It also turns on three options: `completion_check.report_together`
  (one reminder with every problem, so one check can't hide another),
  `repeated_edit_warning.show_lines` (a repeated failure shows the file's current lines) and `tests_pass_check.after_each_edit` (the result
  of each edit says which tests now fail). Replies are limited to 4,096 tokens (`max_reply_tokens`).
- `edit_test_agent`: `edit` plus `test_agent`.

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
`max_tool_result_chars`, `max_reply_tokens` (off by default), and the sampling options `temperature`, `top_p`, `top_k` and `seed`. A sampling option
that is not set is not sent, so the model's own default applies. In an experiment, `seed` is the first repeat's seed.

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
agent-lab --profile full --scaffolds -research_state          # chat without one scaffold
agent-lab experiment --task-id research-state-malformed-results --models qwen3:14b   # uses qwen3-14b
```

Every trace's `run_context.harness` and every experiment `report.json` record:
- the profile (name, source, `extends` chain, resolved scaffolds, settings, options and a fingerprint);
- how it was selected (`flag`, `model:<name>` or `default`).

## Prompt text

All text the harness sends to the model is in `local_agent_lab/prompts/`, one TOML file per owner (`base.toml`
or `<scaffold>.toml`). It covers the system prompt, injected messages, reminders, guard errors and tool-description
sentences. Each text has an ID:

| ID | What it is |
|---|---|
| `base.intro`, `base.section.<name>` | the system prompt's opening and section titles |
| `<owner>.system.<key>` | a system-prompt bullet, placed with `after` / `before` another bullet's ID |
| `<owner>.<key>` | a message, reminder or error, e.g. `completion_check.missing_files` |
| `<owner>.tool.<key>` | a tool-description sentence, shown while that scaffold is on |

Texts are templates: the harness fills in `$name` placeholders (`$files`, `$path`, ...), and `$$` is a literal
dollar sign. A scaffold's bullets are only placed in the system prompt while it is on, and a scaffold reads
its other texts through `ctx.prompts.text("<id>", name=value)`.

**Changing wording for a model:** override any ID in a profile:

```toml
[prompts]
"completion_check.missing_files" = "You stopped before editing $files. Edit them now with edit_file, then answer."
"base.system.approvals" = """- Treat "yes" or "do that" as approval of your last proposal only."""
```

An override is rejected if:
- its ID is unknown;
- it belongs to a scaffold the profile doesn't enable;
- it uses a placeholder the default doesn't have.

It may leave placeholders out. Overrides follow `extends`, go into the profile fingerprint, and are listed in
`run_context.harness.prompt_overrides`. Every text also gets its own fingerprint in
`run_context.prompt_fingerprints`, so you can see exactly which text changed between two runs.

```bash
agent-lab prompt list --profile full          # IDs, placeholders, and which are overridden
agent-lab prompt show --profile full          # the system prompt labelled by bullet, then every other text
agent-lab prompt show --id base.tool_limit    # one template
agent-lab prompt diff full my-profile         # how two profiles' text differs
```

`reading_strategy` also has the options `prompt` and `follow_ups`, so its system-prompt bullets and its
truncation follow-ups can be switched off separately.

## Measuring a scaffold

Change one thing at a time, and repeat. Local models are not deterministic.

```bash
agent-lab experiment --task-id research-state-malformed-results --models qwen3:8b --profile full
agent-lab experiment --task-id research-state-malformed-results --models qwen3:8b --profile full --scaffolds -test_added_check,-completion_check
```

A scaffold that others depend on can only be removed together with them; here, `test_added_check` needs
`completion_check`. To test wording rather than whether a scaffold is on at all, compare two profiles that
differ only in `[prompts]`.

## Writing a scaffold

Subclass `Scaffold` (`local_agent_lab/scaffolds/base.py`), override only the hooks you need, and add the
class to `REGISTRY` in `local_agent_lab/scaffolds/registry.py`. Its position there is the order its hooks run
in. Put its text in `local_agent_lab/prompts/<name>.toml`, not in the Python code. Any `[system.*]` bullets
there go into the system prompt automatically while it is on; return `False` from `uses_system_prompt()` to
leave them out.

| Hook | When it runs | Typical use |
|---|---|---|
| `start_turn(ctx)` | before the first model call | add messages, publish `ctx.state`, or `ctx.end_turn(answer)` |
| `before_tool(ctx, call)` | before a tool runs | return a result to block or replace the call |
| `after_tool(ctx, call)` | after a tool runs | observe it, rewrite `call.result`, or `ctx.queue_message(...)` |
| `check_final(ctx, draft, nudges)` | the model replied without tool calls | return a reminder to send the turn back |
| `finish_turn(ctx, answer)` | the turn ends normally | record a trace event or annotate the answer |
| `reset()` | the user resets the session | clear state kept across turns |

Queued messages and reminders are sent as user messages marked `[Automatic message ...]`. Ollama moves every system
message to the top of the prompt, so as system messages the model would read them before the work they're about.

Options are keyword arguments to `__init__` with defaults. Profiles set them in `[scaffold_options.<name>]`,
and unknown options are rejected. Scaffolds share data only through `ctx.state`; for example, `task_state`
publishes `files_to_modify`. Declare a dependency with `requires = ("task_state",)`.

A minimal example, a scaffold that reminds the model to run tests after editing.
`local_agent_lab/prompts/run_tests_reminder.toml`:

```toml
[system.run_checks]
section = "implementation"
after = "base.system.direct_requests"
text = "- After changing code, run the relevant tests before you answer."

[text]
reminder = "You changed $files but did not run a check. Run a relevant test before answering."
```

And the scaffold:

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
            ctx.trace.completion_check(status="nudged", reason="run_tests", missing_files=[])
            return ctx.prompts.text("run_tests_reminder.reminder", files=", ".join(ctx.modified_paths))
        return None
```

Add tests for it alone, and check that with the scaffold off nothing of it remains: no prompt text, no
messages and no trace fields.
