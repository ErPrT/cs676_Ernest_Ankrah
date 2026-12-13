"""The tool-use router: scripted model choices -> real tool execution, no network."""

from personaforge.llm import DemoLLM, ScriptedLLM, ScriptedToolLLM, ToolCall, ToolTurn
from personaforge.orchestrator import MAX_TOOL_ROUNDS, Orchestrator
from personaforge.persona import list_personas
from personaforge.tools import TOOL_SCHEMAS, ToolBox


def call(name, **args):
    return ToolTurn(tool_calls=[ToolCall(id=f"t_{name}", name=name, input=args)], stop_reason="tool_use")


def test_schemas_are_wellformed():
    names = [t["name"] for t in TOOL_SCHEMAS]
    assert len(names) == len(set(names))
    for t in TOOL_SCHEMAS:
        assert t["input_schema"]["type"] == "object" and t["description"]


def test_model_chooses_list_then_replies(tmp_path):
    llm = ScriptedToolLLM(script=[call("list_personas"), ToolTurn(text="You have none yet.")])
    result = Orchestrator(llm, tmp_path).handle("who do I have?")
    assert result.reply == "You have none yet."
    # the tool_result block was fed back to the model on the second request
    second = llm.calls[1]["messages"]
    assert second[-1]["content"][0]["type"] == "tool_result"
    assert second[-1]["content"][0]["tool_use_id"] == "t_list_personas"
    assert "no personas" in second[-1]["content"][0]["content"].lower()


def test_tools_and_system_prompt_are_sent(tmp_path):
    llm = ScriptedToolLLM(script=[ToolTurn(text="hi")])
    Orchestrator(llm, tmp_path).handle("hello")
    assert llm.calls[0]["tools"] == TOOL_SCHEMAS
    assert "stage manager" in llm.calls[0]["system"]


def test_chained_tools_in_one_request(personas):
    tmp, _ = personas
    llm = ScriptedToolLLM(script=[
        call("list_personas"),
        call("start_conversation", topic="the MRI", participants=["maria", "reyes"], turns=4),
        ToolTurn(text="They talked."),
    ])
    seen = []
    result = Orchestrator(llm, tmp).handle("list them then make maria and reyes talk", on_turn=seen.append)
    assert len(seen) == 4 and result.conversation is not None and len(result.conversation.turns) == 4
    assert any(e.startswith("wrote") for e in result.events)


def test_ambiguous_participants_are_refused_not_guessed(personas):
    tmp, _ = personas   # three personas exist
    out = ToolBox(ScriptedLLM(["x"]), tmp).run("start_conversation", {"topic": "anything"})
    assert out.is_error and "Ask the user" in out.content and "Maria Delgado" in out.content


def test_unknown_participant_lists_whats_available(personas):
    tmp, _ = personas
    out = ToolBox(ScriptedLLM(["x"]), tmp).run("start_conversation", {"topic": "t", "participants": ["maria", "zed"]})
    assert out.is_error and "zed" in out.content and "Dr. Samuel Reyes" in out.content


def test_turns_are_clamped(personas):
    tmp, _ = personas
    box = ToolBox(ScriptedLLM(["line"]), tmp)
    out = box.run("start_conversation", {"topic": "t", "participants": ["maria", "reyes"], "turns": 10_000})
    assert not out.is_error and len(box.last_conversation.turns) == 30
    box.run("start_conversation", {"topic": "t", "participants": ["maria", "reyes"], "turns": 0})
    assert len(box.last_conversation.turns) == 2


def test_same_persona_twice_is_rejected(personas):
    tmp, _ = personas
    out = ToolBox(ScriptedLLM(["x"]), tmp).run("start_conversation", {"topic": "t", "participants": ["maria", "Maria Delgado"]})
    assert out.is_error


def test_empty_create_asks_instead_of_inventing(tmp_path):
    out = ToolBox(ScriptedLLM(["x"]), tmp_path).run("create_persona", {"description": "   "})
    assert out.is_error and "Ask the user" in out.content
    assert list_personas(tmp_path) == []


def test_bad_arguments_and_unknown_tools_do_not_raise(tmp_path):
    box = ToolBox(ScriptedLLM(["x"]), tmp_path)
    assert box.run("create_persona", {"bogus": 1}).is_error
    assert box.run("delete_everything", {}).is_error
    assert box.run("list_personas", "not a dict").is_error
    assert box.run("start_conversation", {"topic": "t", "turns": "many"}).is_error


def test_ask_user_ends_the_loop_with_the_question(tmp_path):
    llm = ScriptedToolLLM(script=[call("ask_user", question="What kind of persona?"), ToolTurn(text="SHOULD NOT BE REACHED")])
    result = Orchestrator(llm, tmp_path).handle("create a persona")
    assert result.reply == "What kind of persona?"
    assert len(llm.calls) == 1


def test_loop_is_bounded(tmp_path):
    llm = ScriptedToolLLM(script=[call("list_personas")] * 50)
    result = Orchestrator(llm, tmp_path).handle("loop forever")
    assert len(llm.calls) == MAX_TOOL_ROUNDS
    assert "stopped" in result.reply.lower()


def test_tool_loop_failure_falls_back_to_regex(tmp_path):
    class Broken(ScriptedLLM):
        def complete_with_tools(self, *a, **k):
            raise ConnectionError("api down")
    result = Orchestrator(Broken(["(chat)"]), tmp_path).handle("list personas")
    assert "No personas yet" in result.reply
    assert any("fallback" in e for e in result.events)


def test_plain_llm_without_tools_uses_regex(tmp_path):
    result = Orchestrator(ScriptedLLM(["hello there"]), tmp_path).handle("how are you?")
    assert result.reply == "hello there"


def test_history_is_bounded_and_remembers_created_personas(tmp_path):
    llm = ScriptedToolLLM(script=[ToolTurn(text="ok")] * 40)
    orch = Orchestrator(llm, tmp_path)
    for i in range(20):
        orch.handle(f"message {i}")
    assert len(orch.exchanges) == 8
    sent = llm.calls[-1]["messages"]
    assert sent[0]["content"] == "message 11" and sent[-1]["content"] == "message 19"


def test_exchanges_keep_tool_pairs_together(tmp_path):
    llm = ScriptedToolLLM(script=[call("list_personas"), ToolTurn(text="none"), ToolTurn(text="second")])
    orch = Orchestrator(llm, tmp_path)
    orch.handle("one")
    orch.handle("two")
    msgs = llm.calls[-1]["messages"]
    kinds = [(m["role"], m["content"] if isinstance(m["content"], str) else m["content"][0]["type"]) for m in msgs]
    assert kinds == [("user", "one"), ("assistant", "tool_use"), ("user", "tool_result"), ("assistant", "text"), ("user", "two")]


def test_demo_planner_handles_a_multi_step_request(tmp_path):
    """Offline mode: the keyword planner chains list -> talk through the real loop."""
    orch = Orchestrator(DemoLLM(), tmp_path)
    orch.handle("create a persona doctor")
    orch.handle("create a persona patient")
    result = orch.handle("list personas then have them talk about the results for 4 turns")
    assert result.conversation is not None and len(result.conversation.turns) == 4


def test_transcripts_are_never_mistaken_for_personas(personas):
    """Regression: transcripts used to be saved next to persona files and then listed as an 'Unnamed' persona."""
    tmp, specs = personas
    box = ToolBox(ScriptedLLM(["line"]), tmp)
    box.run("start_conversation", {"topic": "t", "participants": ["maria", "reyes"], "turns": 2})
    assert len(list_personas(tmp)) == len(specs)
    assert len(list((tmp / "transcripts").glob("*.md"))) == 1
