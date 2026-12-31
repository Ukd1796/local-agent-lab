# Usage and reference

Detailed setup, agent usage, tools, evaluation and examples. Run all commands from the repository root.

## Requirements and setup

- macOS with Ollama installed and running
- Python 3.11 or newer
- `uv` (recommended) or Python's `venv` and `pip`
- A Tavily API key
- A Qwen model installed in Ollama with tool-calling support

From the repository root:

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
.venv/bin/python -m local_agent_lab --no-think
```

The structured task-state request keeps thinking disabled independently of this setting.

```bash
ollama pull qwen3:8b
.venv/bin/python -m local_agent_lab
```

Or use the installed command:

```bash
.venv/bin/agent-lab
```

Type `/exit` to quit or `/reset` to clear conversation history. The terminal streams Qwen's `Thinking:` channel separately from `Qwen:` answer text when the model provides it.

## Tool structure

Built-in tools live in `local_agent_lab/tools/dispatcher.py`. At startup, the CLI asks whether to grant this session access to `WORKSPACE_ROOT`. If allowed, it scans the workspace at startup and refreshes a bounded file inventory before every request. The model receives that inventory and can use generic filesystem tools (`list_files`, `read_file`, `search_files`, `write_file`, and `edit_file`) across multiple projects inside the workspace. The default is the repository itself. Paths are relative to that workspace root; include a project folder in the path when needed. Set `WORKSPACE_ROOT` in `.env` to choose a different workspace (for example `..` to make sibling projects available). Relative values are resolved from the repository root.

The filesystem tools skip dependency/build folders, reject symlinks and paths outside the workspace root, limit file size, and do not expose `.env` secrets. For Python code questions involving a named function or method, the `find_function_or_method` tool returns exact or regex matches, plus close-name suggestions for likely typos, in the specified file. The agent then reads the selected line range before explaining the implementation. This tool is read-only and does not search outside the requested file.

Qwen is instructed to inspect relevant files before making edits and to edit only when the user asks for a change. The dispatcher passes tool names, descriptions, and argument schemas to Ollama, then routes selected calls. To add a tool, register it with `ToolDispatcher.register_tool(...)`.

Search results are tracked as candidate sources and snippets; they are not marked sufficient or verified by search alone. For workspace answers, search matches provide path, line, and matched text as locators; the agent is prompted to read relevant source before answering. Tool results are bounded as valid JSON; when a result is truncated, the runtime directs the model to continue with narrower reads and records that truncation in the trace. The execution trace stores the active objective, subtask, constraints and task-state decision, along with tool names, redacted arguments, workspace evidence, and model/tool events. There is currently no automated claim evaluator, and web source pages are not fetched.

The interactive CLI saves one JSON file per CLI session in `traces/`. It adds each completed prompt/answer turn to that file, including events and recognized workspace evidence, and updates the file after every answer. The agent continues with its normal conversation history. Trace files are local artifacts and are ignored by Git.

## Task specifications

`local_agent_lab.task_spec.TaskSpec` describes a task independently of the agent, its execution trace, and any evaluator. Its `evaluation_config` is an open, JSON-compatible dictionary for task-specific criteria; it contains data only, not evaluation logic. Example specs for code modification, debugging, and code understanding are in `examples/task_specs.py` and can be printed with `.venv/bin/python -m examples.task_specs`.

## Standalone evaluation

The top-level `local_agent_lab.evaluation` package evaluates saved traces without importing or starting the agent runtime. Call `evaluate(task, trace, environment)` directly, or use the JSON loaders and example CLI:

```bash
.venv/bin/python -m examples.evaluate_trace traces/session_<id>.json --turn 1 --example code-understanding
```

The final environment is supplied by the caller as a `FinalEnvironment` or JSON snapshot. It can provide modified files, final file contents, test results, and deterministic behavior results. The evaluator never runs configured test commands itself. V1 deterministically evaluates configured tests, file changes, behavior results, required source evidence, tool availability/argument shape, explicit forbidden tools, recovery signals, and trace metrics. For an explanation task with an answer key, the answer can be checked through the provider-neutral `LLMJudge` interface. The former Claim Evaluator is not included. Metrics the trace does not record, such as tool latency and completion-token counts, remain `null`; tool failure details are limited to the success flag recorded in the trace.

Run deterministic evaluator tests with:

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_evaluator.py' -v
```

The SWE task experiment uses the same provider-neutral `LLMJudge` interface when a judge is selected.
Add `OPENAI_API_KEY` to `.env` and pass `--judge openai` to check the answers to read-only tasks against their
answer keys. Edit tasks never use the judge: tests, hidden checks and the changed files score them. The default
`--judge none` leaves answers unchecked. `OPENAI_JUDGE_MODEL` selects the OpenAI model (default `gpt-4o`;
`gpt-4o-mini` passed answers that contradict the key).

```bash
.venv/bin/agent-lab experiment --tasks smoke --judge openai
```

To run only one task, select its ID. For example:

```bash
.venv/bin/agent-lab experiment \
  --task-id explain-file-read-ranges --models qwen3:8b --no-think --judge openai
```

Tasks come from a suite (default `lab-v1`; see [SUITES.md](SUITES.md)). Each task starts from a fresh copy
of the suite's repository at its pinned commit, which is printed and recorded in the reports. The agent
code that runs is the live working tree.

### Compare setups

A **setup** is one model with one profile. Name several of each, and repeat every task:

```bash
.venv/bin/agent-lab experiment --tasks all --models qwen3:8b,qwen3:14b \
  --profile full,minimal --repeats 5 --no-think --num-ctx 32k
```

To compare with a hosted model, use the `openai:` prefix. It needs `OPENAI_API_KEY` in `.env`, and the calls cost money:

```bash
.venv/bin/agent-lab experiment --tasks edits --profile full --models openai:gpt-6-luna
```

GPT-6 models run with reasoning off. Models that cannot switch it off, such as `gpt-6.2-sol`, do not work here.

- **Seeds:** repeat 1 uses seed 1, repeat 2 uses seed 2, and so on, for every setup. A seed makes a run
  repeatable (usually, on the same machine and Ollama version); it does not make one run representative. Running
  the same command again repeats the same samples, so use another base such as `--seed 101` for new ones. If a
  turn is retried because its task state could not be parsed, the retry uses a different, recorded seed.
- **Sampling:** `--temperature`, `--top-p` and `--top-k` override the profile. Unset options use the model's own
  defaults, which are recorded in `report.json` under `model_details`. Avoid temperature 0 for measuring: it
  repeats a single path, and Qwen3 tends to loop there.
- **Order:** models run one after the other. Within a model, the profiles alternate on every task.
- **Resume:** `--resume <run_id>` continues an interrupted experiment and retries runs that ended with an
  error. It refuses if the agent code, suite, setups, judge, model files, Ollama version or GPU changed.
- **Without `--judge`**, a read-only task passes when the lines that hold the answer were read; the answer itself
  is not checked. With a judge, it is compared with the task's answer key, and if the judge call fails the run is
  inconclusive. Each statement in `evaluation.json` keeps the judge's quote and whether it is in the answer.
- **Limits:** every setup gets up to 20 rounds of tool calls per task, unless its profile sets another limit. An
  empty model reply is asked for again up to twice, with a different seed; the trace records each one.

Each experiment writes:

```
experiment_runs/<run_id>/summary.md          pass rate, median time and tool calls per task and setup
experiment_runs/<run_id>/comparison.json     every setup's report
experiment_runs/<run_id>/plan.json           the options, and what --resume checks
experiment_runs/<run_id>/<model>/<profile>/report.json
experiment_runs/<run_id>/<model>/<profile>/tasks/<task>/repeat-01/   evaluation.json, trace.json
```

Pass rates leave out inconclusive runs and errors, which are counted separately. Only compare setups that ran
on the same GPU type and Ollama version; both are recorded under `environment`.

### Run on a rented GPU

Run the whole lab on the GPU machine, not only Ollama: code the model writes then runs on a disposable
machine, and Ollama's port, which has no authentication, stays private. By estimate, `qwen3:14b` with a 32k
window needs about 15 GB of GPU memory. The runner warns if part of a model does not fit.

```bash
git clone https://github.com/Ukd1796/local-agent-lab && cd local-agent-lab
uv venv && uv pip install --python .venv/bin/python -e .
ollama pull qwen3:8b && ollama pull qwen3:14b       # with `ollama serve` running
.venv/bin/python -m unittest discover -s tests && .venv/bin/agent-lab suite validate lab-v1
```

Start long experiments inside `tmux`, so that they survive a lost connection. Keep the repository and Ollama's
models (`OLLAMA_MODELS`) on a persistent volume, and copy `experiment_runs/` back before deleting the machine.

The standalone trace evaluator also accepts `--judge openai`, for tasks with an answer key. Both commands report judge errors as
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
