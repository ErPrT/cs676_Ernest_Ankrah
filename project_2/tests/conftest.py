"""Shared test helpers: persona factories and a dialogue-producing fake model."""

from dataclasses import dataclass, field
from typing import Dict, List

import pytest

from personaforge.persona import PersonaSpec, save_persona


def make_spec(name: str, role: str = "person") -> PersonaSpec:
    return PersonaSpec(name=name, role=role, summary=f"{name}, a test {role}", body=f"# {name}\n\nA test persona.")


@pytest.fixture
def personas(tmp_path):
    """Three saved personas in a temp dir; returns (dir, specs)."""
    specs = [make_spec("Maria Delgado", "patient"), make_spec("Dr. Samuel Reyes", "doctor"), make_spec("Nurse Priya Nair", "nurse")]
    for s in specs:
        save_persona(s, tmp_path)
    return tmp_path, specs


@dataclass
class LineLLM:
    """Fake model whose dialogue lines are given in order; records what it saw."""

    lines: List[str]
    seen: List[Dict] = field(default_factory=list)
    fail_on: int = -1   # 0-based call index that raises

    def complete(self, system, messages, max_tokens=2048):
        i = len(self.seen)
        self.seen.append({"system": system, "messages": messages})
        if i == self.fail_on:
            raise RuntimeError("simulated API outage")
        return self.lines[i % len(self.lines)]
