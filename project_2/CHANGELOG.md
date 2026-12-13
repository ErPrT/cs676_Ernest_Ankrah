# Changelog

Versioning: MAJOR.MINOR.PATCH. Public API = names in `personaforge.__all__`. New optional parameters and new tools are MINOR; changes to existing return types are MAJOR.

## 0.2.0
- **Tool-use router** (`orchestrator.py`, `tools.py`): the model chooses among `create_persona`, `list_personas`, `start_conversation`, `observe_conversation`, `ask_user` in a bounded loop; regex router kept as automatic fallback.
- **Dynamic turn-taking** (`conversation.py`): `next_speaker=addressed_next_speaker`, `stop_early=True`; `Conversation.ended_reason`.
- **Observer** (`observer.py`): `observe()` returns summary, talk share and flags.
- Conversations survive API failures (retry, then partial transcript); transcripts no longer overwrite each other.
- `ScriptedToolLLM`, `ToolCall`, `ToolTurn` for testing tool loops offline. 82 tests.

## 0.1.0
- Course skeleton.
