"""Scaffolds: optional harness behaviour that a profile switches on (see base.py and registry.py)."""

from .base import Scaffold, ToolCall, TurnContext
from .registry import REGISTRY, ScaffoldError, ScaffoldSet, apply_changes, join_scaffolds_flag, parse_changes

__all__ = [
    "REGISTRY", "Scaffold", "ScaffoldError", "ScaffoldSet", "ToolCall", "TurnContext",
    "apply_changes", "join_scaffolds_flag", "parse_changes",
]
