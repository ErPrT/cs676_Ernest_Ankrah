"""
tools.py — the actions the orchestrator's model can choose from.

Each tool is a JSON schema (what the model sees) plus a method on `ToolBox`
(what actually runs). Two rules keep the loop safe:

  * A tool NEVER raises into the loop. Bad arguments, missing personas and API
    failures come back as an error string, which the model reads and can recover
    from (usually by asking the user). The orchestrator marks them is_error.
  * Anything that could be ambiguous is refused rather than guessed. With six
    personas and no names, `start_conversation` asks which two instead of
    silently picking the first two (the baseline's bug).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .agent import agent_from_spec
from .conversation import Conversation, Turn, addressed_next_speaker, run_conversation, save_transcript
from .llm import LLM
from .observer import observe
from .persona import find_persona, generate_persona, list_personas, save_persona

MIN_TURNS, MAX_TURNS = 2, 30

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "create_persona",
        "description": "Create and save ONE new persona (a character the user can later put in a conversation). "
                       "Call once per character. If the user has not said what kind of person, ask them with ask_user first.",
        "input_schema": {
            "type": "object",
            "properties": {"description": {"type": "string", "description": "Who the character is, e.g. 'a blunt doctor running late'"}},
            "required": ["description"],
        },
    },
    {
        "name": "list_personas",
        "description": "List the personas that currently exist, with their roles. Call this before start_conversation if you are unsure who exists.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "start_conversation",
        "description": "Make two or more existing personas talk. If the user did not name participants and more than two personas exist, "
                       "do not guess: ask the user who should talk using ask_user.",
        "input_schema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "What they talk about / the situation"},
                "participants": {"type": "array", "items": {"type": "string"}, "description": "Persona names (or unambiguous parts of names). Omit only if exactly two personas exist."},
                "turns": {"type": "integer", "description": f"Maximum lines of dialogue, {MIN_TURNS}-{MAX_TURNS}. Default 6."},
                "dynamic": {"type": "boolean", "description": "True lets characters address each other and choose who speaks next, and end early when they finish; false is strict alternation."},
            },
            "required": ["topic"],
        },
    },
    {
        "name": "observe_conversation",
        "description": "Summarise and check the most recent conversation: who talked how much, character breaks, repetition, failures.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "ask_user",
        "description": "Ask the user ONE clarifying question and stop. Use when a required detail is missing or ambiguous.",
        "input_schema": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]},
    },
]


@dataclass
class ToolOutcome:
    """What running one tool produced."""

    content: str                      # text fed back to the model as the tool_result
    is_error: bool = False
    events: List[str] = field(default_factory=list)   # "wrote temp/x.md" lines for the UI
    ask: Optional[str] = None         # set by ask_user: stop the loop and show this to the user


class ToolBox:
    """Executes tool calls against one persona directory and one model."""

    def __init__(
        self,
        llm: LLM,
        persona_dir: Path,
        on_turn: Optional[Callable[[Turn], None]] = None,
        on_start: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.llm = llm
        self.persona_dir = Path(persona_dir)
        self.on_turn = on_turn
        self.on_start = on_start
        self.last_conversation: Optional[Conversation] = None

    # -- dispatch --------------------------------------------------------------

    def run(self, name: str, args: Dict[str, Any]) -> ToolOutcome:
        """Run one tool by name. Never raises."""
        handler = {
            "create_persona": self._create_persona,
            "list_personas": self._list_personas,
            "start_conversation": self._start_conversation,
            "observe_conversation": self._observe,
            "ask_user": self._ask_user,
        }.get(name)
        if handler is None:
            return ToolOutcome(f"Unknown tool '{name}'. Available: {', '.join(t['name'] for t in TOOL_SCHEMAS)}.", is_error=True)
        if not isinstance(args, dict):
            return ToolOutcome("Tool arguments must be an object.", is_error=True)
        try:
            return handler(**args)
        except TypeError as exc:                       # wrong / unexpected argument names
            return ToolOutcome(f"Bad arguments for {name}: {exc}", is_error=True)
        except Exception as exc:  # noqa: BLE001 — API failures, disk errors
            return ToolOutcome(f"{name} failed: {type(exc).__name__}: {exc}", is_error=True)

    # -- tools -----------------------------------------------------------------

    def _create_persona(self, description: str = "") -> ToolOutcome:
        if not isinstance(description, str) or not description.strip():
            return ToolOutcome("description is empty. Ask the user what kind of person to create.", is_error=True)
        spec = generate_persona(description.strip(), self.llm)
        path = save_persona(spec, self.persona_dir)
        return ToolOutcome(f"Created '{spec.name}' (role: {spec.role}). Summary: {spec.summary}", events=[f"wrote {path}"])

    def _list_personas(self) -> ToolOutcome:
        specs = list_personas(self.persona_dir)
        if not specs:
            return ToolOutcome("There are no personas yet.")
        return ToolOutcome("\n".join(f"- {s.name} (role: {s.role}): {s.summary}" for s in specs))

    def _start_conversation(self, topic: str = "", participants: Optional[List[str]] = None,
                            turns: int = 6, dynamic: bool = False) -> ToolOutcome:
        if not isinstance(topic, str) or not topic.strip():
            return ToolOutcome("topic is empty. Ask the user what they should talk about.", is_error=True)
        try:
            turns = int(turns)
        except (TypeError, ValueError):
            return ToolOutcome("turns must be an integer.", is_error=True)
        turns = max(MIN_TURNS, min(MAX_TURNS, turns))   # clamp: a runaway model must not run up a bill

        available = list_personas(self.persona_dir)
        if participants:
            specs = []
            for name in participants:
                found = find_persona(str(name), self.persona_dir)
                if found is None:
                    names = ", ".join(s.name for s in available) or "none"
                    return ToolOutcome(f"No persona matches '{name}'. Existing personas: {names}.", is_error=True)
                specs.append(found)
        else:
            if len(available) != 2:
                names = ", ".join(s.name for s in available) or "none"
                return ToolOutcome(f"Cannot choose participants automatically: there are {len(available)} personas ({names}). "
                                   "Ask the user which ones should talk.", is_error=True)
            specs = available
        if len({s.name for s in specs}) < 2:
            return ToolOutcome("A conversation needs at least two different personas.", is_error=True)

        agents = [agent_from_spec(s, self.llm) for s in specs]
        if self.on_start:
            self.on_start(topic.strip())
        convo = run_conversation(agents, topic=topic.strip(), turns=turns, on_turn=self.on_turn,
                                 next_speaker=addressed_next_speaker if dynamic else None, stop_early=bool(dynamic))
        self.last_conversation = convo
        path = save_transcript(convo, self.persona_dir / "transcripts")   # own folder, timestamped: never overwrites, never mistaken for a persona
        lines = "\n".join(f"{t.speaker}: {t.text}" for t in convo.turns)
        return ToolOutcome(f"Conversation finished ({len(convo.turns)} turns, ended by {convo.ended_reason}). Transcript:\n{lines}",
                           events=[f"wrote {path}"])

    def _observe(self) -> ToolOutcome:
        if self.last_conversation is None:
            return ToolOutcome("There is no conversation to observe yet. Start one first.", is_error=True)
        report = observe(self.last_conversation, self.llm)
        return ToolOutcome(report.render())

    def _ask_user(self, question: str = "") -> ToolOutcome:
        q = question.strip() if isinstance(question, str) else ""
        return ToolOutcome("Question shown to the user.", ask=q or "Could you tell me a bit more about what you want?")
