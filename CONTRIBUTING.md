# Contributing

Thanks for your interest. This project measures how much of a local model's coding-agent performance comes
from the **harness** around it (context window, edit tools, completion checks, prompts, thinking mode) and how
much from the model. Contributions that add evidence are the most valuable kind.

The project is an early prototype. Interfaces may change; open an issue before starting anything large.

## Ways to contribute

1. **Run the tasks on your own setup and share the results.** A different model, quantisation, machine or
   Ollama version is useful on its own. Open an issue with your `comparison.json` and the `run_context` block
   from one `trace.json`. Those record the code hash, settings, prompt fingerprints and model digest, so the
   run can be compared and reproduced.
2. **Add a task** to `datasets/swe_tasks_v1.json`. A good task:
   - has one clear instruction;
   - lists `expected_files` (or an empty list for a read-only task);
   - includes `evaluation_notes` and `failure_modes`;
   - for an edit task, has a check that **fails before** the change and **passes after** it.
   Say in the PR which commit you validated it against.
3. **Report a failure mode.** If an agent run fails in an interesting way, open an issue with the run's
   `trace.json` and `evaluation.json` and say what you expected.
4. **Improve the harness or the evaluator.** Keep each change small and measurable. A harness change should
   come with a run on at least one task, before and after, using `--variant` to label it.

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
.venv/bin/python -m local_agent_lab.experiments.runner \
  --task-id research-state-malformed-results \
  --models qwen3:8b --no-think --num-ctx 32k --variant my-change
```

- Results go to `experiment_runs/`, which is git-ignored.
- `--judge openai` adds an LLM judge and needs `OPENAI_API_KEY`.
- Local models run at a non-zero temperature, so **one run is an anecdote**. Repeat a task several times
  before claiming that a change helps.

## Pull requests

- Run the test suite and add tests for new behaviour.
- Never commit `.env`, API keys, traces or run outputs.
- Describe what changed and why. For a harness change, say how you measured it.
- By submitting a contribution you agree that it is licensed under the project's
  [Apache License 2.0](LICENSE).
