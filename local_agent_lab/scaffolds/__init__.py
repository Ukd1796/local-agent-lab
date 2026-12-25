"""Scaffolds: optional harness behaviour that a profile switches on (see base.py and registry.py)."""

from .base import PromptFragment, Scaffold, ToolCall, TurnContext
from .registry import REGISTRY, ScaffoldError, ScaffoldSet, apply_changes, parse_changes

__all__ = [
    "PromptFragment", "REGISTRY", "Scaffold", "ScaffoldError", "ScaffoldSet", "ToolCall", "TurnContext",
    "apply_changes", "parse_changes",
]
