# Contributing

Thanks for your interest. This project measures how much of a local model's coding-agent performance comes
from the **harness** around it (context window, edit tools, completion checks, prompts, thinking mode) and how
much from the model. Contributions that add evidence are the most valuable kind.

The project is an early prototype. Interfaces may change; open an issue before starting anything large.

## Ways to contribute

1. **Run the tasks on your own setup and share the results.** A different model, quantisation, machine or
   Ollama version is useful on its own. Open a "Share results" issue with your `summary.md`, `comparison.json`
   and the `run_context` block from one `trace.json`. Remove private folder paths first. Those files record the
   code hash, settings, prompt fingerprints and model digest, so the run can be compared and reproduced.
2. **Add a task** with `agent-lab suite new lab-v1 <task-id>` (see [docs/SUITES.md](docs/SUITES.md)). A good task:
   - has one clear instruction;
   - lists `expect.files` (or none, for a read-only task, which lists `expect.evidence_files`);
   - for an edit task, has hidden checks that test the behaviour rather than one implementation, and a
     reference `solution.patch`.
   `agent-lab suite validate lab-v1 --tasks <task-id>` must pass. It also checks that the checks fail
   before the fix. You can also contribute a whole suite for another repository.
3. **Report a failure mode.** If an agent run fails in an interesting way, open an issue with the run's
   `trace.json` and `evaluation.json` and say what you expected.
4. **Add a scaffold** (see [docs/SCAFFOLDS.md](docs/SCAFFOLDS.md)). It should be off by default, own all of
   its prompt text and trace fields, and come with tests for it alone. Show a run on at least one task with
   and without it, for example `--profile full --scaffolds -your_scaffold`.
5. **Share a profile** that works well for a model, including any `[prompts]` wording changes. Add it to
   `profiles/` with the runs that support it, and include `agent-lab prompt diff full <your-profile>` in the PR.
6. **Improve the base harness or the evaluator.** Keep each change small and measurable.
   If it changes what the `full` profile sends to the model, say so in the PR.

## Development setup

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), and [Ollama](https://ollama.com) with a
tool-calling model (for example `ollama pull qwen3:8b`).

```bash
uv venv
uv pip install --python .venv/bin/python -e .
cp .env.example .env        # then fill in only the keys you need
.venv/bin/python -m unittest discover -s tests
```

The unit tests use fake models and need neither Ollama nor API keys.

## Running an experiment

```bash
.venv/bin/agent-lab experiment \
  --task-id research-state-malformed-results \
  --models qwen3:8b --no-think --num-ctx 32k --profile full,minimal --repeats 5 --variant my-change
```

- Results go to `experiment_runs/`, which is git-ignored.
- `--judge openai` adds an LLM judge and needs `OPENAI_API_KEY`.
- Local models run at a non-zero temperature, so **one run is an anecdote**. Use `--repeats 5` or more
  before claiming that a change helps, and compare setups run on the same machine and Ollama version.

## Pull requests

- Run the test suite and add tests for new behaviour.
- Never commit `.env`, API keys, traces or run outputs.
- Describe what changed and why. For a harness change, say how you measured it.
- By submitting a contribution you agree that it is licensed under the project's
  [Apache License 2.0](LICENSE).
