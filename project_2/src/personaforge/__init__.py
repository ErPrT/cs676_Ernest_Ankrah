"""
PersonaForge — an agent-to-agent persona simulation package.

The idea in four lines:

    spec  = generate_persona("a patient with chronic back pain", llm)
    path  = save_persona(spec)              # writes temp/<name>.md
    agent = agent_from_spec(spec, llm)      # markdown + model = a mind
    run_conversation([doctor, patient], topic="the test results")

A persona is a markdown file. An agent is that file plus a model. A conversation
is agents taking turns. Everything else is plumbing.
"""

from .agent import PersonaAgent, agent_from_spec
from .conversation import Conversation, Turn, addressed_next_speaker, round_robin, run_conversation, save_transcript
from .llm import LLM, ClaudeLLM, ScriptedLLM, ScriptedToolLLM, ToolCall, ToolTurn, default_llm
from .observer import ObserverReport, observe
from .orchestrator import Orchestrator, Result
from .persona import (
    PersonaSpec,
    find_persona,
    generate_persona,
    list_personas,
    load_persona,
    save_persona,
)

__version__ = "0.2.0"

__all__ = [
    "PersonaAgent",
    "agent_from_spec",
    "Conversation",
    "Turn",
    "run_conversation",
    "save_transcript",
    "addressed_next_speaker",
    "round_robin",
    "ObserverReport",
    "observe",
    "ScriptedToolLLM",
    "ToolCall",
    "ToolTurn",
    "LLM",
    "ClaudeLLM",
    "ScriptedLLM",
    "default_llm",
    "Orchestrator",
    "Result",
    "PersonaSpec",
    "find_persona",
    "generate_persona",
    "list_personas",
    "load_persona",
    "save_persona",
]
