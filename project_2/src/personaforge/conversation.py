"""
conversation.py — put two or more agents in a room and let them talk.

The loop is deliberately dumb: agents take strict turns in the order given, for
a fixed number of turns, and then it stops. No agent decides who speaks next and
no agent can interrupt. Making that smarter is one of the more interesting
things you can do with this project.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from .agent import PersonaAgent

# A policy that picks who speaks next. Returning None ends the conversation.
NextSpeaker = Callable[[List[PersonaAgent], List["Turn"]], Optional[PersonaAgent]]


@dataclass
class Turn:
    """One line of dialogue."""

    speaker: str
    text: str


@dataclass
class Conversation:
    """A completed dialogue, plus the setup that produced it."""

    topic: str
    participants: List[str]
    turns: List[Turn] = field(default_factory=list)
    # Why the loop stopped: "turn limit", "closure", "repetition" or "error: ...".
    ended_reason: str = "turn limit"

    def transcript(self) -> str:
        """Render as plain text, suitable for saving or printing."""
        header = f"# Conversation: {self.topic}\n\nParticipants: {', '.join(self.participants)}\n\n"
        footer = f"\n\n_Ended: {self.ended_reason}_"
        return header + "\n\n".join(f"**{t.speaker}:** {t.text}" for t in self.turns) + footer


# ---- turn-taking policies ----------------------------------------------------

def round_robin(agents: List[PersonaAgent], history: List[Turn]) -> PersonaAgent:
    """The original policy: strict alternation in list order."""
    spoken = sum(1 for t in history if t.speaker != "Scene")
    return agents[spoken % len(agents)]


def _mentions(text: str, agent: PersonaAgent) -> Optional[int]:
    """
    Position of the first time `text` addresses `agent`: by full name or by any
    single name part longer than two letters ("Priya", "Reyes", "Nurse"). Titles
    like "Dr" are too short to count, so "Dr." alone never addresses anyone.
    """
    parts = agent.name.replace(".", "").split()
    candidates = {agent.name.lower().replace(".", "")} | {p.lower() for p in parts}
    lowered = text.lower().replace(".", "")
    hits = [m.start() for c in candidates if len(c) > 2 for m in re.finditer(rf"\b{re.escape(c)}\b", lowered)]
    return min(hits) if hits else None


def addressed_next_speaker(agents: List[PersonaAgent], history: List[Turn]) -> PersonaAgent:
    """
    Dynamic turn-taking by rule (no model call):

      1. If the last line names another agent, that agent answers.
      2. Otherwise the agent who has been silent longest speaks.
      3. Nobody speaks twice in a row.

    This is what makes a three-way conversation behave: "Dr. Reyes, what do you
    think?" actually goes to Dr. Reyes instead of whoever is next in the list.
    """
    spoken = [t for t in history if t.speaker != "Scene"]
    last = spoken[-1] if spoken else None
    others = [a for a in agents if last is None or a.name != last.speaker]

    if last is not None:
        named = [(pos, a) for a in others if (pos := _mentions(last.text, a)) is not None]
        if named:
            return min(named, key=lambda pa: pa[0])[1]

    def last_spoke(agent: PersonaAgent) -> int:
        for i in range(len(spoken) - 1, -1, -1):
            if spoken[i].speaker == agent.name:
                return i
        return -1  # never spoke: highest priority

    return min(others, key=lambda a: (last_spoke(a), agents.index(a)))


_CLOSURE = re.compile(r"\b(goodbye|good bye|see you|talk (to you )?later|that'?s all|take care|we'?re done)\b", re.I)


def _words(text: str) -> set:
    return set(re.findall(r"[a-z']+", text.lower()))


def similarity(a: str, b: str) -> float:
    """Jaccard similarity of two lines' word sets: 1.0 means identical vocabulary."""
    wa, wb = _words(a), _words(b)
    return len(wa & wb) / len(wa | wb) if wa | wb else 0.0


def _stop_reason(history: List[Turn]) -> Optional[str]:
    """Detect a finished or stuck conversation from the last few lines."""
    spoken = [t for t in history if t.speaker != "Scene"]
    if len(spoken) >= 2 and all(_CLOSURE.search(t.text) for t in spoken[-2:]):
        return "closure"
    # Two different near-identical lines in a row, or the same line coming back
    # after a gap: the agents are looping.
    if len(spoken) >= 4 and similarity(spoken[-1].text, spoken[-3].text) > 0.9 and similarity(spoken[-2].text, spoken[-4].text) > 0.9:
        return "repetition"
    return None


def run_conversation(
    agents: List[PersonaAgent],
    topic: str,
    turns: int = 6,
    on_turn: Optional[Callable[[Turn], None]] = None,
    next_speaker: Optional[NextSpeaker] = None,
    stop_early: bool = False,
    retries: int = 1,
) -> Conversation:
    """
    Run a conversation between the given agents.

    :param agents:       two or more PersonaAgents.
    :param topic:        seeds the opening; each agent sees it as the situation.
    :param turns:        maximum lines of dialogue.
    :param on_turn:      called after each line, so a UI can print as it goes.
    :param next_speaker: who speaks next. Default is strict round-robin (the
                         original behaviour); pass `addressed_next_speaker` for
                         dynamic turn-taking.
    :param stop_early:   end before `turns` when both sides say goodbye or the
                         agents start repeating themselves.
    :param retries:      extra attempts when a model call fails. If it still
                         fails, the conversation ends with what was said so far
                         and `ended_reason` explains why (nothing is lost).
    """
    if len(agents) < 2:
        raise ValueError("a conversation needs at least two agents")
    if turns < 1:
        raise ValueError("turns must be at least 1")

    pick = next_speaker or round_robin
    conversation = Conversation(topic=topic, participants=[a.name for a in agents])

    # The topic is injected as a scene-setting turn from a narrator. Every agent
    # sees it as context but nobody has to answer it directly.
    history: List[Turn] = [Turn(speaker="Scene", text=topic)]

    for _ in range(turns):
        speaker = pick(agents, history)
        if speaker is None:
            conversation.ended_reason = "closure"
            break

        text = None
        error: Optional[Exception] = None
        for attempt in range(retries + 1):
            try:
                text = speaker.respond(history)
                break
            except Exception as exc:  # noqa: BLE001 — API errors must not lose the transcript
                error = exc
                if attempt < retries:
                    time.sleep(min(0.5 * (attempt + 1), 2.0))
        if text is None:
            conversation.ended_reason = f"error: {type(error).__name__} while {speaker.name} was speaking"
            break

        turn = Turn(speaker=speaker.name, text=text)
        history.append(turn)
        conversation.turns.append(turn)

        if on_turn is not None:
            on_turn(turn)

        if stop_early:
            reason = _stop_reason(history)
            if reason:
                conversation.ended_reason = reason
                break

    return conversation


def save_transcript(conversation: Conversation, directory, filename: Optional[str] = None):
    """
    Write the transcript to disk next to the personas that produced it.

    With no `filename`, a timestamped one is chosen so a new conversation never
    overwrites the last (it used to always write conversation.md).
    """
    from datetime import datetime
    from pathlib import Path

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = filename or f"conversation-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.md"
    path = directory / name
    path.write_text(conversation.transcript(), encoding="utf-8")
    return path


# =============================================================================
# YOUR TASK
# =============================================================================
#
#  1. Turn-taking is strict round-robin. Real conversations do not alternate
#     politely. Who should decide who speaks next — a rule, or a model?
#
#  2. Conversations end after N turns regardless of whether anything was
#     resolved. There is no notion of the discussion being finished.
#
#  3. The "Scene" turn is a hack: a fake speaker that exists only to inject the
#     topic. Is there a cleaner way to set a scene?
#
#  4. Nobody observes the conversation. A third agent could summarize it, judge
#     it, or score whether the doctor actually answered the patient's question —
#     which is the natural bridge to the AI-judge requirement in the final
#     presentation rubric.
#
#  5. `save_transcript` always writes to the same filename, so each conversation
#     overwrites the last one.
#
#  6. If one agent's reply fails, the whole conversation raises and everything
#     said so far is lost.
