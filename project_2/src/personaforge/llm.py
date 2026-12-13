"""
llm.py — the thin layer between a persona and a model.

Everything in this package that needs to "think" goes through the `LLM`
protocol below. There are two implementations:

    ClaudeLLM    real Claude calls. Needs ANTHROPIC_API_KEY.
    ScriptedLLM  returns canned strings. No key, no network, no cost.

That split is deliberate and it is the reason this project is testable. The
unit tests in `tests/` inject a ScriptedLLM, so they run in milliseconds for
free, and `main.py --offline` uses one too so you can see the whole app work
before you have configured anything.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol

# Claude Opus 5 is the most capable model. While you are iterating you may want
# "claude-haiku-4-5" — a persona conversation makes one call per turn, and those
# add up. Say which model produced your submitted transcripts.
DEFAULT_MODEL = "claude-opus-5"


class LLM(Protocol):
    """Anything that can turn a system prompt plus a transcript into a reply."""

    def complete(self, system: str, messages: List[Dict[str, str]], max_tokens: int = 2048) -> str:
        ...


@dataclass
class ToolCall:
    """One tool invocation requested by the model."""

    id: str
    name: str
    input: Dict[str, Any]


@dataclass
class ToolTurn:
    """
    One model reply in a tool-use loop: optional text plus zero or more tool calls.

    `stop_reason` is "tool_use" when the model wants its calls executed and
    "end_turn" when it is done. Kept provider-neutral so the orchestrator and the
    tests never touch Anthropic response objects.
    """

    text: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    stop_reason: str = "end_turn"

    def assistant_blocks(self) -> List[Dict[str, Any]]:
        """This turn as the content blocks the API expects in the next request."""
        blocks: List[Dict[str, Any]] = []
        if self.text:
            blocks.append({"type": "text", "text": self.text})
        for call in self.tool_calls:
            blocks.append({"type": "tool_use", "id": call.id, "name": call.name, "input": call.input})
        return blocks


class ToolLLM(Protocol):
    """An LLM that can also pick tools. Optional: plain `LLM`s still work everywhere."""

    def complete_with_tools(
        self, system: str, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], max_tokens: int = 1024
    ) -> ToolTurn:
        ...


# =============================================================================
# ⚠️  NEEDS YOUR OWN API KEY — AND SHIPPED UNVERIFIED
# =============================================================================
# REQUIRES A KEY. ClaudeLLM is every real model call in this package. Without
# ANTHROPIC_API_KEY it raises with instructions rather than failing quietly. Get
# a key at https://console.anthropic.com/ and put it in `.env` (copy
# `.env.example`). Calls are billed to you, and a conversation costs one call
# per turn, so six turns is six calls plus one per persona created.
#
# You do not need a key to work on this project: `uv run pytest` and
# `uv run main.py --offline` exercise the whole package for free.
#
# VERIFIED LIVE. `complete()` has been run against the real API end to end:
# personas are authored, saved, and hold character across a multi-turn
# conversation. One bug surfaced during that run, in persona.py rather than
# here — the model intermittently omits the closing '---' of the frontmatter,
# which the parser used to reject, silently producing a character called
# "Unnamed". The parser now tolerates it.
# =============================================================================


@dataclass
class ClaudeLLM:
    """
    Real Claude. One method, deliberately — this package only ever needs to say
    "here is who you are, here is the conversation so far, what do you say next".

    The client is created lazily so importing this module never requires a key.
    """

    model: str = DEFAULT_MODEL
    _client: Any = field(default=None, repr=False)

    def _get_client(self) -> Any:
        if self._client is None:
            import anthropic

            if not os.getenv("ANTHROPIC_API_KEY"):
                raise RuntimeError(
                    "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key, "
                    "or run in offline mode: uv run main.py --offline"
                )
            self._client = anthropic.Anthropic()
        return self._client

    def complete(self, system: str, messages: List[Dict[str, str]], max_tokens: int = 2048) -> str:
        """Send one request and return the concatenated text of the reply."""
        response = self._get_client().messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
        )

        # Claude can decline a request; content is empty or partial when it does.
        if response.stop_reason == "refusal":
            return "[declined to respond]"

        return "".join(block.text for block in response.content if block.type == "text").strip()

    def complete_with_tools(
        self, system: str, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], max_tokens: int = 1024
    ) -> ToolTurn:
        """
        One step of the tool-use loop: send the conversation plus tool schemas and
        return the model's text and requested calls.

        UNVERIFIED AGAINST THE LIVE API: written to the documented Messages API
        shape (`tools=`, `tool_use` / `tool_result` blocks) and tested only with
        ScriptedToolLLM. Run it once with your key before relying on it.
        """
        response = self._get_client().messages.create(
            model=self.model, max_tokens=max_tokens, system=system, messages=messages, tools=tools
        )
        if response.stop_reason == "refusal":
            return ToolTurn(text="[declined to respond]")
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        calls = [ToolCall(id=b.id, name=b.name, input=dict(b.input)) for b in response.content if b.type == "tool_use"]
        return ToolTurn(text=text, tool_calls=calls, stop_reason="tool_use" if calls else "end_turn")


@dataclass
class ScriptedToolLLM:
    """
    Test double for the tool-use loop: replays a list of ToolTurns, then ends.

    Like ScriptedLLM it records every request in `.calls`, so tests can assert on
    what the orchestrator sent (including the tool_result blocks it fed back).
    It also answers plain `complete()` calls with `plain_reply`, so one object can
    stand in for the stage manager as well.
    """

    script: List[ToolTurn] = field(default_factory=list)
    plain_reply: str = "(scripted reply)"
    calls: List[Dict[str, Any]] = field(default_factory=list)
    _i: int = 0

    def complete(self, system: str, messages: List[Dict[str, Any]], max_tokens: int = 2048) -> str:
        self.calls.append({"system": system, "messages": list(messages), "tools": None})
        return self.plain_reply

    def complete_with_tools(
        self, system: str, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], max_tokens: int = 1024
    ) -> ToolTurn:
        self.calls.append({"system": system, "messages": list(messages), "tools": tools})
        if self._i >= len(self.script):
            return ToolTurn(text="(script exhausted)")
        turn = self.script[self._i]
        self._i += 1
        return turn


@dataclass
class ScriptedLLM:
    """
    A fake model that replays a fixed list of replies, then loops.

    Used by the tests and by `--offline`. It records every call it received in
    `.calls`, which makes it easy to assert that a persona's markdown actually
    reached the system prompt.
    """

    replies: List[str] = field(default_factory=lambda: ["(scripted reply)"])
    calls: List[Dict[str, Any]] = field(default_factory=list)

    def complete(self, system: str, messages: List[Dict[str, str]], max_tokens: int = 2048) -> str:
        self.calls.append({"system": system, "messages": list(messages)})
        return self.replies[(len(self.calls) - 1) % len(self.replies)]


_DEMO_DIALOGUE = [
    "I understand. Could you tell me more about when the symptoms started?",
    "That has been going on for about three weeks now, mostly in the mornings.",
    "Have you noticed anything that makes it better or worse?",
    "Coffee seems to make it worse, and lying down helps a little.",
    "Thank you, that is useful. I would like to run a couple of tests.",
    "Whatever you think is best, doctor. I just want to feel normal again.",
]

_DEMO_PERSONA = """---
name: {name}
role: {role}
summary: a demo persona generated in offline mode
---

# {name}

## Background
This persona was produced by the offline stub, not by a model. Run without
`--offline` to get a real character written by Claude.

## Personality
- Placeholder
- Placeholder

## How they speak
- In whatever the scripted stub happens to return
"""


@dataclass
class DemoLLM:
    """
    The offline stub used by `--offline`.

    A single ScriptedLLM cannot serve both jobs: asked to author a persona it
    would return a line of dialogue, and you would get a character named
    "Unnamed". So this one looks at the system prompt and answers in the shape
    the caller expects — persona markdown for the author prompt, dialogue for
    everything else.
    """

    calls: List[Dict[str, Any]] = field(default_factory=list)

    def complete(self, system: str, messages: List[Dict[str, str]], max_tokens: int = 2048) -> str:
        self.calls.append({"system": system, "messages": list(messages)})
        request = messages[-1]["content"] if messages else ""

        # The persona-author prompt is the only one that asks for frontmatter.
        if "role: <one lowercase word" in system:
            description = request.replace("Write a persona for:", "").strip()
            words = [w for w in description.split() if w.isalpha()]
            role = words[0].lower() if words else "person"
            return _DEMO_PERSONA.format(name=description[:40].title() or "Demo Persona", role=role)

        if "conversation observer" in system.lower():
            return "Offline observer: a short exchange took place; no model was consulted for this summary."

        if "stage manager" in system.lower():
            return "Offline mode — I'm a stub. Try: create a persona doctor"

        return _DEMO_DIALOGUE[(len(self.calls) - 1) % len(_DEMO_DIALOGUE)]


    def complete_with_tools(
        self, system: str, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], max_tokens: int = 1024
    ) -> ToolTurn:
        """
        Offline stand-in for tool selection: a keyword planner, NOT a model.

        It finds the user's latest typed message, lists the intents it mentions in
        the order they appear (create / list / talk / observe), and emits the next
        unfinished one as a tool call. That is enough to demo the full loop and
        multi-step requests offline; it understands nothing beyond those keywords.
        """
        self.calls.append({"system": system, "messages": list(messages), "tools": tools})
        # Latest human message = last user message whose content is plain text.
        idx = max(i for i, m in enumerate(messages) if m["role"] == "user" and isinstance(m["content"], str))
        text = messages[idx]["content"]
        done = sum(
            1 for m in messages[idx + 1:] if m["role"] == "user" and isinstance(m["content"], list)
            for b in m["content"] if b.get("type") == "tool_result"
        )
        low = text.lower()
        found = []
        for kind, pat in [("create", r"\b(?:create|make|add|build|generate)\b.*?\bpersona"), ("list", r"\b(?:list|show)\b.*?\bpersonas?\b"),
                          ("talk", r"\b(?:talk|converse|discuss|chat|argue)\b|\bstart a conversation\b|\bconversation between\b"), ("observe", r"\b(?:observe|summari[sz]e|review|analy[sz]e)\b")]:
            m = re.search(pat, low)
            if m:
                found.append((m.start(), kind))
        found.sort()
        if done >= len(found):
            if not found:
                return ToolTurn(text="Offline mode — I'm a stub. Try: create a persona doctor")
            # Relay the last tool result when it is short (a list, an observer
            # report, an error); a long one is a transcript the user already saw.
            last = next((b for m in reversed(messages) if m["role"] == "user" and isinstance(m["content"], list)
                         for b in m["content"] if b.get("type") == "tool_result"), None)
            if last and (last.get("is_error") or len(last["content"]) < 700):
                return ToolTurn(text=last["content"])
            return ToolTurn(text="Done.")
        kind = found[done][1]
        if kind == "create":
            desc = re.split(r"persona\s*(?:for|of|who is|that is|:)?\s*", low, maxsplit=1)[-1]
            desc = re.split(r"\b(?:then|and then|,)\b", desc)[0].strip()
            args: Dict[str, Any] = {"description": desc}
            name = "create_persona"
        elif kind == "list":
            name, args = "list_personas", {}
        elif kind == "observe":
            name, args = "observe_conversation", {}
        else:
            name = "start_conversation"
            topic = re.search(r"\babout\s+(.*)$", low)
            cleaned = re.sub(r"\s+(?:for\s+\d+\s+turns?|freely|dynamically)\b", "", topic.group(1)).strip() if topic else ""
            args = {"topic": cleaned or "an initial consultation"}
            who = re.search(r"\bbetween\s+(.*?)(?:\s+about\b|$)", low)
            if who:
                args["participants"] = [w.strip() for w in re.split(r"\s+and\s+|,", who.group(1)) if w.strip()]
            n = re.search(r"\b(\d+)\s+turns?\b", low)
            if n:
                args["turns"] = int(n.group(1))
            if re.search(r"\b(freely|dynamic|argue)\b", low):
                args["dynamic"] = True
        return ToolTurn(tool_calls=[ToolCall(id=f"demo_{len(self.calls)}", name=name, input=args)], stop_reason="tool_use")


def default_llm(offline: bool = False, model: Optional[str] = None) -> LLM:
    """Pick an implementation. Central so you only change this in one place."""
    if offline:
        return DemoLLM()
    return ClaudeLLM(model=model or DEFAULT_MODEL)
