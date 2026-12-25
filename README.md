# local-agent-lab

**How much of a local model's coding-agent performance comes from the model, and how much from the harness
around it?**

local-agent-lab is a small, readable coding agent for local models served by [Ollama](https://ollama.com).
It comes with an evaluator and an experiment runner. You can change one harness setting at a time, such as
the context window, edit-tool guards, completion checks, prompts or thinking mode, and measure the effect on
real repository tasks with full run provenance.

> **Status:** early prototype (v0.1). Interfaces will change. Results so far are single runs on a single
> machine; treat them as leads, not conclusions.

Experimental agent runtime for reliable execution, not another generic agent framework.

This project explores how to make local agents safer and easier to evaluate: bounded tool calling, typed execution traces, task state, evidence events, workspace restrictions and deterministic tests with fake models.

## Recent pilot
I compared Qwen3 8B and 14B on five tasks using deterministic checks and semantic review. Explanation tasks largely passed in no think mode, while the edit task failed. The experiments surfaced looping, over exploration, ungrounded completion claims, evaluator false positives and judge errors. This is a pilot failure analysis, not a model ranking.

## What I am building next
- Repeatable one-variable ablations with repeats/seeds, so harness effects are measured rather than single-run leads
- Evaluator trust and grounding: fewer false positives, and final answers checked against evidence. Progress control, write guards and completion checks already exist as switchable scaffolds; measuring and hardening them comes next
- Tasks on external repositories, beyond the lab-v1 suite on this repository
- Stronger/bigger open-weight models on the same tasks, and hosted serving comparisons later (the current adapter is Ollama; hosted/vLLM support does not exist yet)

## Honest status
Prototype. No independent claim evaluator yet, and web search snippets are not independently verified.

## Why the harness matters: an example

Ollama applies its own small default context window unless the client sets `num_ctx`. It **silently drops
the start of longer prompts**, which is where the system prompt and task state live. In a direct check, a
prompt of ~5,550 tokens was cut to 2,050 tokens, and the model could no longer answer a question about its
own system message. With `num_ctx` set to 32k, it read all 5,550 tokens and answered correctly.

In an agent run, the prompt grew to ~26,900 characters while the tokens Ollama actually read stayed under
~4,000. The agent re-read files it had just edited, ignored a reminder, and ran out of tool calls. After the
fix, the token count tracked the prompt size and those behaviours disappeared. That was one run per condition,
so it is not yet a measured effect. Producing measured effects like this is what the project is for.

## What's inside

| Part | Path | What it does |
|---|---|---|
| Base harness | `local_agent_lab/core/` | The agent turn and the bounded model/tool loop, with plain tools, history and provenance |
| Scaffolds | `local_agent_lab/scaffolds/` | Optional help you can switch on and off: task state, completion checks, edit guards, reading guidance and more |
| Profiles | `local_agent_lab/profiles/`, `profiles/` | Named setups (scaffolds, options, settings) for a model; auto-selected by model name |
| Evaluator | `local_agent_lab/evaluation/` | Scores a saved trace against a task: tests, diffs, destructive-edit checks, tool use, an optional LLM judge |
| Experiments | `agent-lab experiment` | Runs a suite's tasks, each on a fresh workspace, then writes traces, evaluations and comparisons |
| Task suites | `suites/`, `local_agent_lab/suites/` | Tasks as folders, with hidden checks and reference solutions; `lab-v1` has 15 tasks on this repository |
| Provenance | `local_agent_lab/provenance.py` | Records the code hash, git state, prompt and tool fingerprints, model digest and settings for every run |

## Quickstart

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), and Ollama with a tool-calling model.

```bash
ollama pull qwen3:8b
uv venv
uv pip install --python .venv/bin/python -e .
cp .env.example .env                                # optional keys: TAVILY_API_KEY (web search), OPENAI_API_KEY (judge)
.venv/bin/python -m unittest discover -s tests      # no Ollama or API keys needed
```

Chat with the agent. The default profile is `minimal`, the bare harness; `full` turns on every scaffold.

```bash
.venv/bin/agent-lab --profile full --num-ctx 32k
```

Run one task as an experiment. Choose the profile with `--profile`, adjust it with `--scaffolds
-reading_strategy` (or `+name`), and set the context window with `--num-ctx` (`4k`, `8k`, `16k`, `32k`, `40k` or a token
count).

```bash
.venv/bin/agent-lab experiment \
  --task-id research-state-malformed-results \
  --models qwen3:8b --no-think --num-ctx 32k --profile full
```

Make a profile for your model, and it is picked automatically whenever that model runs:

```bash
.venv/bin/agent-lab profiles new qwen3-8b --from full --model qwen3:8b
.venv/bin/agent-lab profiles
```

All text sent to the model is in `local_agent_lab/prompts/*.toml`, by ID. A profile can replace any of it in a
`[prompts]` table, so wording is tested just like scaffolds. `agent-lab prompt show --profile full` prints
the prompt a profile sends, and `agent-lab prompt diff A B` shows how two profiles differ.

Compare setups with several profiles and repeats. Every setup uses the same seeds, and an interrupted
experiment continues with `--resume <run_id>` (see [docs/USAGE.md](docs/USAGE.md#compare-setups)):

```bash
.venv/bin/agent-lab experiment --tasks smoke --models qwen3:8b --profile full,minimal --repeats 5 --no-think
```

Results are written to `experiment_runs/<run_id>/`; `summary.md` there has the pass rates. Add `--judge openai` for the LLM judge.

Each task runs on a fresh copy of its suite's repository at a pinned commit, so the tasks don't change
when the lab does. `agent-lab suite validate lab-v1` proves every task is valid and solvable.

## Documentation

- [docs/SUITES.md](docs/SUITES.md): task suites, writing tasks with hidden checks, and validation.
- [docs/SCAFFOLDS.md](docs/SCAFFOLDS.md): the base harness, each scaffold, profiles, prompt text and
  overrides, and how to write a scaffold.
- [docs/USAGE.md](docs/USAGE.md): setup, the agent CLI, tools, standalone evaluation, examples and
  troubleshooting.
- [docs/GUIDE.md](docs/GUIDE.md): architecture, the request lifecycle, data and permissions, and the
  evidence trace.
- [CONTRIBUTING.md](CONTRIBUTING.md): how to contribute results, tasks and harness changes.

## Contributing

The most useful contributions are **results from your own model and hardware**, **new tasks**, and **harness
changes measured before and after**. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[Apache License 2.0](LICENSE).
