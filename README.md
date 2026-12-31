# local-agent-lab

[![Tests](https://github.com/Ukd1796/local-agent-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/Ukd1796/local-agent-lab/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache_2.0-blue)](LICENSE)

**How much of a coding agent's ability comes from the model, and how much from the harness around it?**

The harness is everything around the model: its tools, its prompts, and what it is told after each step.
local-agent-lab is a small coding agent for open models, with an experiment runner that changes one part of the
harness at a time and measures the effect on real code changes.

![Share of runs passed with no added help, the first harness and the new harness. GPT-6 Luna: 56%, 78% and 94%. Qwen4 35B: 28%, 44% and 78%.](docs/images/results-v0.5.png)

**The same open model went from passing 5 of 18 runs to 14 of 18, with no change to the model itself.**

[Results](#results-so-far) · [Quickstart](#quickstart) · [How it works](#how-it-works) · [Contribute](#contributing) · [Docs](#documentation)

> **Status:** early prototype (v0.5). Interfaces will change. The results come from a small number of runs on one
> set of tasks, so treat them as leads, not conclusions.

## Results so far

Each model made the same 9 code changes in this repository, twice per setup. A run passes only if hidden checks
confirm the code is right, the model added a test, no old test was removed, and all tests pass.

| Profile | What it adds | GPT-6 Luna passed | Qwen4 35B passed | Qwen4 35B code right |
|---|---|---|---|---|
| `minimal` | Nothing: a plain agent with tools | 5 of 9 | 5 of 18 | 9 of 18 |
| `full` | The first harness: task state, edit guards, completion checks | 14 of 18 | 8 of 18 | 12 of 18 |
| `full_read` | Reading code by name, and an outline for long files | 13 of 18 | not run | not run |
| `full_read_tests` | `full_read`, plus test results after every edit | **17 of 18** | **14 of 18** | **15 of 18** |

What we learned:

- **Models often weren't told that their tests failed.** In all 9 failed Luna runs with `full` and `full_read`, the
  code was right but a test Luna had written or changed was wrong. The tests only ran once it said it was finished,
  and in 8 of the 9 it ran out of tool calls first. Showing the results after every edit let it fix them.
- **Better tools for reading gave the open model more time to edit.** With `full`, 4 of 18 Qwen4 runs never made an
  edit. With `full_read_tests`, 1 did.
- **Luna's code was right in every run.** The harness helped it finish the job, not write better code.

Keep in mind:

- 18 runs per setup is few, so part of these differences could be chance.
- The harness was improved by studying failures on these same 9 tasks. It still has to prove itself on others.
- Qwen4 is `qwen4:35b-a3b` in Ollama on one NVIDIA A40 with a 32k context window. Both models ran with thinking off.

To repeat the open-model runs (54 runs, on a GPU with about 24 GB of memory or more):

```bash
ollama pull qwen4:35b-a3b
.venv/bin/agent-lab experiment --tasks edits --models qwen4:35b-a3b \
  --profile minimal,full,full_read_tests --repeats 2 --no-think --num-ctx 32k --judge none
```

## Quickstart

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), and Ollama with a tool-calling model.

```bash
git clone https://github.com/Ukd1796/local-agent-lab
cd local-agent-lab
ollama pull qwen3:8b
uv venv
uv pip install --python .venv/bin/python -e .
cp .env.example .env                                # optional keys: TAVILY_API_KEY (web search), OPENAI_API_KEY (judge)
.venv/bin/python -m unittest discover -s tests      # no Ollama or API keys needed
```

Chat with the agent. The default profile is `minimal`, the bare harness; `full` adds the first set of scaffolds.
The new `full_read_tests` profile is for experiments, because it runs the project's tests after every edit.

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

## How it works

1. **A task** is a real code change, such as fixing a bug, on a repository pinned to one commit.
2. **The agent** gets a fresh copy and at most 20 rounds of tool calls. Its **profile** decides how much help it gets.
3. **Hidden checks** that the model never sees decide whether the code is right.
4. **The report** compares profiles and models. Every run saves its full trace, settings and code version.

The help comes in small parts called **scaffolds**. Each can be switched on or off, so its effect can be measured
on its own.

### What's inside

| Part | Path | What it does |
|---|---|---|
| Base harness | `local_agent_lab/core/` | The agent turn and the bounded model/tool loop, with plain tools, history and provenance |
| Scaffolds | `local_agent_lab/scaffolds/` | Optional help you can switch on and off: task state, completion checks, edit guards, reading guidance and more |
| Profiles | `local_agent_lab/profiles/`, `profiles/` | Named setups (scaffolds, options, settings) for a model; auto-selected by model name |
| Evaluator | `local_agent_lab/evaluation/` | Scores a saved trace against a task: tests, diffs, destructive-edit checks, tool use, an optional LLM judge |
| Experiments | `agent-lab experiment` | Runs a suite's tasks, each on a fresh workspace, then writes traces, evaluations and comparisons |
| Task suites | `suites/`, `local_agent_lab/suites/` | Tasks as folders, with hidden checks and reference solutions; `lab-v1` has 15 tasks on this repository |
| Provenance | `local_agent_lab/provenance.py` | Records the code hash, git state, prompt and tool fingerprints, model digest and settings for every run |

## Why the harness matters: an example

Ollama applies its own small default context window unless the client sets `num_ctx`. It **silently drops
the start of longer prompts**, which is where the system prompt and task state live. In a direct check, a
prompt of ~5,550 tokens was cut to 2,050 tokens, and the model could no longer answer a question about its
own system message. With `num_ctx` set to 32k, it read all 5,550 tokens and answered correctly.

In an agent run, the prompt grew to ~26,900 characters while the tokens Ollama actually read stayed under
~4,000. The agent re-read files it had just edited, ignored a reminder, and ran out of tool calls. After the
fix, the token count tracked the prompt size and those behaviours disappeared. That was one run per condition,
so it is not yet a measured effect. Producing measured effects like this is what the project is for.

## Roadmap

| Version | Question | How it will be tested |
|---|---|---|
| **v0.5** (now) | Can a better harness help the same model pass more tasks? | Nine code changes in this repository |
| **v0.6** | Does the harness still help on a project it wasn't tuned on? | About ten recent, real fixes from an outside Python project, with the harness frozen first |
| **v0.7** | Does memory help from one task to the next? | Series of related tasks in one project, with and without memory |
| **v1.0** | Which results hold up? | At least three outside projects, three open models including a small one, and five repeats per task |

v1.0 doesn't depend on the harness winning. "It only helps on the tasks it was tuned on" would be a result worth
publishing too. Anyone should be able to repeat the v1.0 results with one command.

After that: fine-tuning a small open model on the mistakes that remain.

**Know a good project to test on?** Small to medium-sized, written in Python, with fast tests:
[suggest it](https://github.com/Ukd1796/local-agent-lab/issues/new?template=propose-task.yml).

## Contributing

You don't need a big GPU or deep knowledge of the code to help:

| If you have | You could |
|---|---|
| A model running in Ollama | Run the tasks and [share the results](https://github.com/Ukd1796/local-agent-lab/issues/new?template=share-results.yml), good or bad |
| A project you know well | [Propose a task](https://github.com/Ukd1796/local-agent-lab/issues/new?template=propose-task.yml) from it. This is the most useful test of the harness |
| An idea for helping the model | Write a [scaffold](docs/SCAFFOLDS.md) and measure runs with and without it |

[CONTRIBUTING.md](CONTRIBUTING.md) explains the setup. The unit tests need no model and no API keys.

## Documentation

- [docs/SUITES.md](docs/SUITES.md): task suites, writing tasks with hidden checks, and validation.
- [docs/SCAFFOLDS.md](docs/SCAFFOLDS.md): the base harness, each scaffold, profiles, prompt text and
  overrides, and how to write a scaffold.
- [docs/USAGE.md](docs/USAGE.md): setup, the agent CLI, tools, standalone evaluation, examples and
  troubleshooting.
- [docs/GUIDE.md](docs/GUIDE.md): architecture, the request lifecycle, data and permissions, and the
  evidence trace.
- [CONTRIBUTING.md](CONTRIBUTING.md): how to contribute results, tasks and harness changes.

## License

[Apache License 2.0](LICENSE).
