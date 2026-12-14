"""Task descriptions and evaluator-facing expectations, independent of execution."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class TaskSpec:
    """Serializable task definition; contains criteria, but no evaluation logic."""

    task_id: str
    task_type: str
    instruction: str
    constraints: list[str] = field(default_factory=list)
    expected_outcome: str = ""
    evaluation_config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary for storage or a future evaluator."""
        return asdict(self)
