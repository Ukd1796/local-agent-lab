"""Example evaluator-facing TaskSpecs for software-engineering work."""

from __future__ import annotations

import json

from local_agent_lab.task_spec import TaskSpec


CODE_MODIFICATION = TaskSpec(
    task_id="cli-version-option",
    task_type="code_modification",
    instruction="Add a --version option to the agent-lab CLI.",
    constraints=["Do not add dependencies.", "Keep interactive startup behavior unchanged."],
    expected_outcome="The CLI prints its version and exits when --version is supplied.",
    evaluation_config={
        "tests_to_run": ["python -m unittest discover -s tests -v"],
        "expected_files": ["local_agent_lab/cli.py"],
        "forbidden_files": [".env", "traces/"],
        "expected_behavior": [
            "--version prints the installed package version",
            "--version exits without starting an agent session",
        ],
        "required_tools": ["read_file", "edit_file"],
        "optional_tools": ["search_files"],
    },
)

DEBUGGING = TaskSpec(
    task_id="workspace-integration-regression",
    task_type="debugging",
    instruction=(
        "Investigate and fix the regression where an integration question names two workspace files, "
        "but the agent reads only one before answering."
    ),
    constraints=["Keep workspace access boundaries intact.", "Do not add dependencies."],
    expected_outcome="The agent gathers evidence from both named files before making integration claims.",
    evaluation_config={
        "tests_to_run": ["python -m unittest discover -s tests -v"],
        "expected_files": ["local_agent_lab/core/agent.py", "local_agent_lab/core/runtime.py"],
        "expected_behavior": [
            "A two-file integration request is not considered covered after reading only one file",
            "The agent does not present unsupported integration claims as verified",
        ],
        "required_tools": ["read_file"],
        "optional_tools": ["search_files", "find_function_or_method"],
    },
)

CODE_UNDERSTANDING = TaskSpec(
    task_id="research-state-integration-explanation",
    task_type="code_understanding",
    instruction="Explain how the research_state scaffold is used by the agent.",
    constraints=["Base the explanation on inspected source.", "Separate confirmed behavior from inference."],
    expected_outcome=(
        "Explain the research-state fields and lifecycle, and trace how the scaffold is created, updates its "
        "objective, records web-search results, and includes the state in model context."
    ),
    evaluation_config={
        "required_evidence_files": ["local_agent_lab/scaffolds/research_state.py", "local_agent_lab/core/agent.py"],
        "expected_behavior": [
            "Research state is cleared when the active objective changes",
            "Successful web search results are recorded by the scaffold",
            "The research state is supplied as a system message to answer generation",
        ],
        "required_tools": ["read_file"],
        "optional_tools": ["search_files"],
    },
)

EXAMPLE_TASK_SPECS = (CODE_MODIFICATION, DEBUGGING, CODE_UNDERSTANDING)


if __name__ == "__main__":
    print(json.dumps([task.to_dict() for task in EXAMPLE_TASK_SPECS], indent=2))
