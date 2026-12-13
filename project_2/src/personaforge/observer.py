"""
observer.py — a third party that watches a conversation and reports on it.

The agents in a conversation never see this module; the observer reads the
finished transcript. It combines two kinds of evidence on purpose:

  * deterministic checks (cheap, testable, run offline): character breaks,
    repetition, one-sided talk time, failed turns, and
  * an optional model-written summary (needs the LLM, degrades gracefully).

The heuristics are *detectors with known blind spots*, not judges — the report
says so, and the project report lists what they miss.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .conversation import Conversation, similarity
from .llm import LLM

# Phrases that mean the model dropped the character. Deliberately narrow: a
# patient who says "I'm an assistant manager" must not be flagged.
_BREAK_PATTERNS = [
    r"\bas an ai\b",
    r"\blanguage model\b",
    r"\bi(?:'m| am) (?:just )?(?:an? )?(?:ai|artificial intelligence|chatbot)\b",
    r"\bi (?:can(?:'|no)t|cannot) (?:role-?play|pretend)\b",
    r"\bin this (?:simulation|role-?play)\b",
]
_STAGE_DIRECTION = re.compile(r"\*[^*\n]{2,80}\*|\([a-z ]{3,40}(?:sighs|smiles|nods|pauses|laughs)[a-z ]*\)", re.I)
_FAILED = re.compile(r"^\[(?:declined to respond|error[^\]]*)\]$", re.I)

_OBSERVER_SYSTEM = """You are a conversation observer for a persona simulation.

You will be given a transcript. Reply with at most three sentences: what the
participants discussed, whether anything was resolved, and one thing that
seemed off (or "nothing"). Do not speak as any participant."""


@dataclass
class Flag:
    """One thing the observer noticed, tied to a turn number (1-based)."""

    kind: str   # "character_break", "stage_direction", "repetition", "one_sided", "failed_turn", "ended_early"
    turn: int
    detail: str


@dataclass
class ObserverReport:
    """What the observer concluded."""

    summary: str
    flags: List[Flag] = field(default_factory=list)
    talk_share: Dict[str, float] = field(default_factory=dict)  # fraction of words per speaker

    @property
    def clean(self) -> bool:
        return not self.flags

    def render(self) -> str:
        lines = [f"**Summary:** {self.summary}"]
        share = ", ".join(f"{n} {p:.0%}" for n, p in self.talk_share.items())
        if share:
            lines.append(f"**Talk share:** {share}")
        if self.flags:
            lines.append("**Flags:**")
            lines += [f"- turn {f.turn}: {f.kind} — {f.detail}" for f in self.flags]
        else:
            lines.append("**Flags:** none (heuristics only; they miss subtle character drift)")
        return "\n".join(lines)


def detect_flags(conversation: Conversation) -> List[Flag]:
    """Run every deterministic check over the transcript."""
    flags: List[Flag] = []
    turns = conversation.turns

    for i, turn in enumerate(turns, 1):
        if _FAILED.match(turn.text.strip()):
            flags.append(Flag("failed_turn", i, f"{turn.speaker}'s reply was a placeholder: {turn.text.strip()}"))
            continue
        low = turn.text.lower()
        if any(re.search(p, low) for p in _BREAK_PATTERNS):
            flags.append(Flag("character_break", i, f"{turn.speaker} sounds like an AI, not their character"))
        if _STAGE_DIRECTION.search(turn.text):
            flags.append(Flag("stage_direction", i, f"{turn.speaker} used narration or stage directions"))

    # A speaker repeating their own earlier line almost word for word.
    for i, turn in enumerate(turns):
        for j in range(i):
            if turns[j].speaker == turn.speaker and len(turn.text.split()) >= 4 and similarity(turns[j].text, turn.text) > 0.85:
                flags.append(Flag("repetition", i + 1, f"{turn.speaker} repeats turn {j + 1}"))
                break

    # One speaker dominating. Needs enough words for the share to mean anything.
    share = talk_share(conversation)
    total_words = sum(len(t.text.split()) for t in turns)
    if len(share) >= 2 and total_words >= 40 and max(share.values()) > 0.75:
        top = max(share, key=share.get)
        flags.append(Flag("one_sided", len(turns), f"{top} produced {share[top]:.0%} of the words"))

    if conversation.ended_reason.startswith("error"):
        flags.append(Flag("ended_early", len(turns), conversation.ended_reason))
    return sorted(flags, key=lambda f: f.turn)


def talk_share(conversation: Conversation) -> Dict[str, float]:
    """Fraction of all spoken words contributed by each participant."""
    words = {name: 0 for name in conversation.participants}
    for t in conversation.turns:
        words[t.speaker] = words.get(t.speaker, 0) + len(t.text.split())
    total = sum(words.values())
    return {n: (w / total if total else 0.0) for n, w in words.items()}


def _heuristic_summary(conversation: Conversation) -> str:
    n = len(conversation.turns)
    who = " and ".join(conversation.participants)
    return f"{n} turns between {who} about '{conversation.topic}'; ended by {conversation.ended_reason}."


def observe(conversation: Conversation, llm: Optional[LLM] = None) -> ObserverReport:
    """
    Produce an ObserverReport. With an `llm`, the summary is model-written; if
    that call fails (or there is no llm) the heuristic summary is used and the
    flags are unaffected — the observer never raises because of the model.
    """
    summary = _heuristic_summary(conversation)
    if llm is not None and conversation.turns:
        try:
            reply = llm.complete(
                _OBSERVER_SYSTEM,
                [{"role": "user", "content": conversation.transcript()}],
                max_tokens=300,
            ).strip()
            if reply:
                summary = reply
        except Exception:  # noqa: BLE001
            pass
    return ObserverReport(summary=summary, flags=detect_flags(conversation), talk_share=talk_share(conversation))
