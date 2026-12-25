"""Evaluate a saved run/session trace without starting the agent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from local_agent_lab.evaluation import (
    FinalEnvironment,
    evaluate,
    load_environment,
    load_execution_trace,
    load_task_spec,
    OpenAIJudge,
)
from examples.task_specs import CODE_MODIFICATION, CODE_UNDERSTANDING, DEBUGGING


EXAMPLES = {
    "code-modification": CODE_MODIFICATION,
    "debugging": DEBUGGING,
    "code-understanding": CODE_UNDERSTANDING,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Run trace JSON or saved session JSON")
    parser.add_argument("--turn", type=int, default=1, help="1-based turn index for a session trace")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--task-spec", type=Path, help="TaskSpec JSON path")
    group.add_argument("--example", choices=EXAMPLES, default="code-understanding")
    parser.add_argument("--environment", type=Path, help="FinalEnvironment JSON path")
    parser.add_argument(
        "--judge", choices=("none", "openai"), default="none",
        help="Optional semantic trajectory judge (OpenAI uses OPENAI_API_KEY from .env/environment).",
    )
    args = parser.parse_args()

    task = load_task_spec(args.task_spec) if args.task_spec else EXAMPLES[args.example]
    trace = load_execution_trace(args.trace, turn=args.turn)
    environment = load_environment(args.environment) if args.environment else FinalEnvironment()
    judge = OpenAIJudge() if args.judge == "openai" else None
    result = evaluate(task, trace, environment, judge=judge)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
