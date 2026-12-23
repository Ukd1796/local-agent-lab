# Local Qwen Research Agent

A local Ollama agent with a model-directed tool dispatcher. Qwen chooses tools from their descriptions, the harness invokes them, then streams the tool results back to the model. It includes Tavily search, current time, calculator, and project-scoped file tools.

See [INSTRUCTIONS.md](INSTRUCTIONS.md) for the architecture, setup details, tool boundaries, evidence flow, limitations, and open-source release notes.

```text
local-qwen-agent/
├── qwen_agent/       # agent, CLI, config, Ollama client, and tools/
├── examples/         # direct Tavily example, research examples, smoke check
├── tests/            # dispatcher and agent tests
├── .env.example      # configuration template; create a local .env from this file
└── pyproject.toml
```

## Requirements and setup

- macOS with Ollama installed and running
- Python 3.11 or newer
- `uv` (recommended) or Python's `venv` and `pip`
- A Tavily API key
- A Qwen model installed in Ollama with tool-calling support

From this directory:

```bash
uv venv
uv pip install --python .venv/bin/python -e .
```

On first setup only, create `.env` from `.env.example`, then add your Tavily API key:

```bash
cp .env.example .env
```

```dotenv
TAVILY_API_KEY=your-tavily-api-key
OLLAMA_MODEL=qwen3:8b
OLLAMA_HOST=http://localhost:11434
OLLAMA_THINK=true
USER_TIMEZONE=Asia/Kolkata
WORKSPACE_ROOT=..
MAX_TOOL_ITERATIONS=5
```

`.env` and `.venv` are ignored by Git. The Tavily key is sent to Tavily over HTTPS and is not printed.

## Run the agent

Set `OLLAMA_THINK=false` to request no thinking output during answer generation. Override the environment
setting for a single interactive run with `--think` or `--no-think`:

```bash
.venv/bin/python -m qwen_agent --no-think
```

The structured task-state request keeps thinking disabled independently of this setting.

```bash
ollama pull qwen3:8b
.venv/bin/python -m qwen_agent
```

Or use the installed command:

```bash
.venv/bin/qwen-agent
```

Type `/exit` to quit or `/reset` to clear conversation history. The terminal streams Qwen's `Thinking:` channel separately from `Qwen:` answer text when the model provides it.

## Tool structure

Built-in tools live in `qwen_agent/tools/dispatcher.py`. At startup, the CLI asks whether to grant this session access to `WORKSPACE_ROOT`. If allowed, it scans the workspace at startup and refreshes a bounded file inventory before every request. The model receives that inventory and can use generic filesystem tools (`list_files`, `read_file`, `search_files`, `write_file`, and `edit_file`) across multiple projects inside the workspace. The default is the parent of `local-qwen-agent`, so sibling folders are available. Paths are relative to that workspace root; include a project folder in the path when needed. Set `WORKSPACE_ROOT` in `.env` to choose a different workspace. Relative values are resolved from this folder.

The filesystem tools skip dependency/build folders, reject symlinks and paths outside the workspace root, limit file size, and do not expose `.env` secrets. For Python code questions involving a named function or method, the `find_function_or_method` tool returns exact or regex matches, plus close-name suggestions for likely typos, in the specified file. The agent then reads the selected line range before explaining the implementation. This tool is read-only and does not search outside the requested file.

Qwen is instructed to inspect relevant files before making edits and to edit only when the user asks for a change. The dispatcher passes tool names, descriptions, and argument schemas to Ollama, then routes selected calls. To add a tool, register it with `ToolDispatcher.register_tool(...)`.

Search results are tracked as candidate sources and snippets; they are not marked sufficient or verified by search alone. For workspace answers, search matches provide path, line, and matched text as locators; the agent is prompted to read relevant source before answering. Tool results are bounded as valid JSON; when a result is truncated, the runtime directs the model to continue with narrower reads and records that truncation in the trace. The execution trace stores the active objective, subtask, constraints and task-state decision, along with tool names, redacted arguments, workspace evidence, and model/tool events. There is currently no automated claim evaluator, and web source pages are not fetched.

The interactive CLI saves one JSON file per CLI session in `traces/`. It adds each completed prompt/answer turn to that file, including events and recognized workspace evidence, and updates the file after every answer. The agent continues with its normal conversation history. Trace files are local artifacts and are ignored by Git.

## Task specifications

`qwen_agent.task_spec.TaskSpec` describes a task independently of the agent, its execution trace, and any evaluator. Its `evaluation_config` is an open, JSON-compatible dictionary for task-specific criteria; it contains data only, not evaluation logic. Example specs for code modification, debugging, and code understanding are in `examples/task_specs.py` and can be printed with `.venv/bin/python -m examples.task_specs`.

## Standalone evaluation

The top-level `agent_evaluator` package evaluates saved traces without importing or starting the agent runtime. Call `evaluate(task, trace, environment)` directly, or use the JSON loaders and example CLI:

```bash
.venv/bin/python -m examples.evaluate_trace traces/session_<id>.json --turn 1 --example code-understanding
```

The final environment is supplied by the caller as a `FinalEnvironment` or JSON snapshot. It can provide modified files, final file contents, test results, and deterministic behavior results. The evaluator never runs configured test commands itself. V1 deterministically evaluates configured tests, file changes, behavior results, required source evidence, tool availability/argument shape, explicit forbidden tools, recovery signals, and trace metrics. Semantic trajectory progress can use the provider-neutral `LLMJudge` interface; without an injected judge it is reported as not evaluated. The former Claim Evaluator is not included. Metrics the trace does not record, such as tool latency and completion-token counts, remain `null`; tool failure details are limited to the success flag recorded in the trace.

Run deterministic evaluator tests with:

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_evaluator.py' -v
```

The SWE task experiment uses the same provider-neutral `LLMJudge` interface when a judge is selected.
Add `OPENAI_API_KEY` to `.env` and pass `--judge openai` to assess each task trajectory; the default
`--judge none` skips semantic assessment. `OPENAI_JUDGE_MODEL` selects the OpenAI model.

```bash
.venv/bin/python examples/run_swe_task_experiment.py --tasks 5 --judge openai
```

To run only one dataset task from a clean snapshot, select its `task_id`. For example, task 5:

```bash
.venv/bin/python examples/run_swe_task_experiment.py \
  --task-id research-state-malformed-results --models qwen3:8b --no-think --judge openai
```

Experiment workspaces start from the repository's current committed `HEAD`, captured once at launch.
The selected base commit is printed and recorded in the reports; uncommitted changes are not included.

The standalone trace evaluator also accepts `--judge openai`. Both commands report judge errors as
not evaluated in the evaluator result rather than treating them as a successful judgment.

## Examples and checks

Call Tavily directly without starting Ollama or the agent:

```bash
.venv/bin/python -m examples.tavily_example "claude code functionality" --domain anthropic.com
```

Run research examples or the live smoke check:

```bash
.venv/bin/python -m examples.research_examples --limit 2
.venv/bin/python -m examples.smoke_test
```

Run the local tests with:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

The examples and smoke check make live Ollama and web requests.

## Troubleshooting

- **Cannot connect to Ollama:** start the Ollama app and check `OLLAMA_HOST`.
- **Model not installed:** run `ollama pull qwen3:8b`, or set `OLLAMA_MODEL` to a name shown by `ollama list`.
- **Tavily returns no results:** check `TAVILY_API_KEY`; domain-specific searches retry without the domain restriction if empty.
- **Qwen does not call a tool:** confirm the model supports tool calling and that the tool has a clear description in the dispatcher.
