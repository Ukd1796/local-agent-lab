# Task suites

A **suite** is a set of tasks plus everything needed to run and score them. `agent-lab experiment`
runs a suite's tasks against a model with a profile. Each task runs on its own fresh workspace, and the
suite's own checks decide pass or fail.

```bash
agent-lab suite                                   # list suites
agent-lab suite show lab-v1                       # tasks, sets, which have checks and solutions
agent-lab suite validate lab-v1                   # prove every task is valid and solvable
agent-lab experiment --suite lab-v1 --tasks smoke --models qwen3:8b --profile full
agent-lab experiment --tasks edits                # a set, comma-separated IDs, a count, or "all"
```

## The built-in suite: `lab-v1`

15 tasks on this repository's own code, pinned to commit `50d4c61`:
- six read-only tasks, which explain code;
- nine edit tasks, which fix bugs or add small features, each with regression tests.

| Set | Tasks |
|---|---|
| `smoke` (the default) | four read-only tasks, then one small edit |
| `read_only` | the six explanation tasks |
| `edits` | the nine edit tasks |

Every edit task has **hidden checks** and a **reference solution**, and `validate` passes for all 15.

**Workspaces:** each task runs on a copy of the repository at the pinned commit, without:
- the old task file;
- the golden snapshot tests the lab had at that commit, which a correct fix to a tool or trace task would fail by design.

Changes to the lab after that commit don't affect the tasks, and the agent code that runs is always your
live tree. So you only need to commit before an experiment if you want the run recorded against a clean
commit.

## Writing tasks

A folder suite looks like this:

```
suites/<suite>/suite.toml
suites/<suite>/tasks/<task-id>/task.toml
suites/<suite>/tasks/<task-id>/checks/test_*.py      hidden checks (edit tasks)
suites/<suite>/tasks/<task-id>/solution.patch        reference fix (edit tasks)
```

`suite.toml`:

```toml
name = "my-project"
description = "Bugs from my project's issue tracker"
kind = "folder"
default_set = "smoke"

[repository]
source = "../../../my-project"    # relative to this folder
commit = "3f2a…"                  # every task starts from this commit
exclude = ["docs/answers"]        # paths removed from each workspace

[tests]
command = "python -m unittest discover -s tests -v"   # run before and after every edit task

[sets]
smoke = ["fix-date-parsing"]
```

`task.toml`:

```toml
type = "bug_fix"            # code_understanding, bug_fix, feature, debugging, ...
difficulty = "easy"
order = 1
instruction = "Fix parse_date so that ... Add a regression test."
context = "Relevant source: src/dates.py; tests: tests/test_dates.py."
constraints = ["Do not change the public signature."]   # extra requirements

[expect]
behavior = "What is true when the task is done."
files = ["src/dates.py", "tests/test_dates.py"]       # files a correct solution changes; [] = read-only
forbidden_files = [".env"]
evidence_files = ["src/dates.py"]                     # read-only tasks: what the answer must be based on
required_tools = ["read_file"]

# Read-only tasks only: where the answer is, and what a correct answer says. The agent never sees these.
[[expect.reference]]
file = "src/dates.py"
lines = [12, 30]                                      # at the pinned commit; the agent must have read them all

[expect.answer_key]
must_say = ["An invalid date raises an error."]       # every one is needed for a pass
must_not_say = ["An invalid date returns None."]      # any one fails the answer

[notes]                     # for people reading runs; never used for scoring
primary_signal = "..."
failure_modes = ["..."]
```

**Hidden checks** are ordinary `unittest` files. They run after the agent finishes, from a copy outside the
workspace, with the workspace as the working directory and on `PYTHONPATH`. The agent never sees them.
Test the behaviour the instruction asks for rather than one implementation, so that any correct fix passes.
Check nothing the instruction leaves out; where it is vague, accept any reasonable reading.
For example, `task-spec-required-field-validation` accepts any validation method, or validation when the object is created.

**The answer key** decides whether a read-only answer is right. The LLM judge gets the reference lines and the
statements, without being told which are mistakes, and says which ones the answer makes, with a quote for each.
A statement counts only if its quote is in the answer, and the pass or fail is computed from that. Only list
what the instruction asks for, one fact per statement: a wrong or unfair key mis-scores every run.

**The reference solution** is a `git diff` made at the pinned commit. It's used only by `validate`.

**Steps to add a task:**

```bash
agent-lab suite new lab-v1 my-task                # or --read-only for a question task
# 1. fill in task.toml and checks/test_accept.py
# 2. in a checkout of the pinned commit: make the fix, then  git diff > suites/lab-v1/tasks/my-task/solution.patch
agent-lab suite validate lab-v1 --tasks my-task
```

For a new suite on another repository: `agent-lab suite init my-project --source ../my-project`. It pins
the repository's current commit.

### What `validate` checks

On a fresh workspace for each task:
- the suite's tests pass at the pinned commit;
- for a read-only task: its evidence files exist, it has reference lines that exist and an answer key, and it
  has no checks or solution;
- for an edit task:
  - the checks **fail** before the solution is applied, so they actually test the task;
  - the solution applies;
  - the files it changes are exactly `expect.files`;
  - with the solution applied, the checks and the suite's tests pass.

Run it after writing a task, and whenever you move a suite to a new commit.

## How a task is scored

1. The suite's tests run before and after the agent.
2. The hidden checks run, and are recorded as `suite_checks` in `evaluation.json`.
3. The evaluator reports on the trace: expected and forbidden files, evidence, tools and recovery.
4. For a read-only task, the optional LLM judge checks the answer against the answer key. It never scores an
   edit task: the tests, hidden checks and parts below measure those directly.

An edit task **passes** when every part below is true and no forbidden file changed:
- `fixed`: the hidden checks pass;
- `test_added`: there is a new test, in any test file (when the task expects one). With unittest, only tests in a
  class with a base class count, because it runs no others;
- `tests_kept`: no existing test was removed or renamed;
- `tests_pass`: the suite's tests pass, including the new ones.

Which files and tools the agent used is reported, but doesn't decide the result: there is more than one good
way to make a change. A read-only task passes when the evaluator and, if used, the judge pass it.

## Other suites

The runner only uses the `Suite` interface in `local_agent_lab/suites/base.py`:
- `tasks` and `sets`;
- `prepare` (make the workspace);
- `test_commands`;
- `score` (the suite's own verdict);
- `task_spec` (for our evaluator);
- `describe` (provenance);
- `validate`, which is optional.

A folder suite is one implementation. An adapter for an existing benchmark would be another: a class
registered under a new `kind` in `local_agent_lab/suites/__init__.py`, using that benchmark's data and
official scorer, while our evaluator still scores the traces. No external adapters exist yet.
