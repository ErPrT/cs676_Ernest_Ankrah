"""Dynamic turn-taking, early stopping, error resilience, unique transcripts."""

import pytest

from conftest import LineLLM, make_spec
from personaforge.agent import agent_from_spec
from personaforge.conversation import (
    Turn, addressed_next_speaker, round_robin, run_conversation, save_transcript, similarity,
)


def three(llm):
    return [agent_from_spec(make_spec(n), llm) for n in ("Maria Delgado", "Dr. Samuel Reyes", "Nurse Priya Nair")]


def test_round_robin_is_still_the_default():
    llm = LineLLM(["a"])
    convo = run_conversation(three(llm), "t", turns=6)
    assert [t.speaker for t in convo.turns] == ["Maria Delgado", "Dr. Samuel Reyes", "Nurse Priya Nair"] * 2


def test_addressed_agent_answers_next():
    agents = three(LineLLM(["x"]))
    history = [Turn("Scene", "t"), Turn("Maria Delgado", "Doctor Reyes, is this serious?")]
    assert addressed_next_speaker(agents, history).name == "Dr. Samuel Reyes"
    history = [Turn("Scene", "t"), Turn("Dr. Samuel Reyes", "Priya, please bring the chart.")]
    assert addressed_next_speaker(agents, history).name == "Nurse Priya Nair"


def test_never_the_same_speaker_twice_and_silent_agent_goes_first():
    agents = three(LineLLM(["x"]))
    history = [Turn("Scene", "t"), Turn("Maria Delgado", "hmm"), Turn("Dr. Samuel Reyes", "well")]
    assert addressed_next_speaker(agents, history).name == "Nurse Priya Nair"   # never spoke
    history.append(Turn("Nurse Priya Nair", "yes"))
    assert addressed_next_speaker(agents, history).name == "Maria Delgado"      # silent longest


def test_self_mention_does_not_pick_self():
    agents = three(LineLLM(["x"]))
    history = [Turn("Scene", "t"), Turn("Maria Delgado", "I am Maria and I am worried.")]
    assert addressed_next_speaker(agents, history).name != "Maria Delgado"


def test_dynamic_conversation_follows_the_addressing():
    llm = LineLLM(["Reyes, what do you think?", "Priya, fetch the chart.", "Of course, doctor."])
    convo = run_conversation(three(llm), "t", turns=3, next_speaker=addressed_next_speaker)
    assert [t.speaker for t in convo.turns] == ["Maria Delgado", "Dr. Samuel Reyes", "Nurse Priya Nair"]


def test_stops_early_on_mutual_goodbye():
    llm = LineLLM(["Let's discuss.", "Sure.", "Thanks, goodbye.", "Goodbye, take care.", "SHOULD NOT SPEAK"])
    agents = three(llm)[:2]
    convo = run_conversation(agents, "t", turns=10, stop_early=True)
    assert convo.ended_reason == "closure" and len(convo.turns) == 4


def test_stops_early_on_repetition():
    llm = LineLLM(["I need the test results today please", "We are still waiting for the lab to call"])
    convo = run_conversation(three(llm)[:2], "t", turns=12, stop_early=True)
    assert convo.ended_reason == "repetition" and len(convo.turns) < 12


def test_without_stop_early_runs_to_the_limit():
    convo = run_conversation(three(LineLLM(["goodbye"]))[:2], "t", turns=5)
    assert len(convo.turns) == 5 and convo.ended_reason == "turn limit"


def test_api_failure_keeps_what_was_said(monkeypatch):
    monkeypatch.setattr("personaforge.conversation.time.sleep", lambda s: None)
    llm = LineLLM(["one", "two", "three"], fail_on=2)
    llm_fail_always = llm
    # fail_on only fails call index 2 once; the retry (call index 3) succeeds
    convo = run_conversation(three(llm)[:2], "t", turns=4, retries=1)
    assert len(convo.turns) == 4 and convo.ended_reason == "turn limit"


def test_persistent_failure_ends_conversation_with_partial_transcript(monkeypatch):
    monkeypatch.setattr("personaforge.conversation.time.sleep", lambda s: None)

    class Dies(LineLLM):
        def complete(self, system, messages, max_tokens=2048):
            if len(self.seen) >= 2:
                raise RuntimeError("down")
            return super().complete(system, messages, max_tokens)

    convo = run_conversation(three(Dies(["a", "b"]))[:2], "t", turns=6, retries=1)
    assert len(convo.turns) == 2 and convo.ended_reason.startswith("error: RuntimeError")


def test_validation():
    agents = three(LineLLM(["x"]))
    with pytest.raises(ValueError):
        run_conversation(agents, "t", turns=0)
    with pytest.raises(ValueError):
        run_conversation(agents[:1], "t")


def test_transcripts_do_not_overwrite_each_other(tmp_path):
    convo = run_conversation(three(LineLLM(["x"]))[:2], "t", turns=2)
    a, b = save_transcript(convo, tmp_path), save_transcript(convo, tmp_path)
    assert a != b and a.exists() and b.exists()
    assert "_Ended: turn limit_" in a.read_text()


def test_similarity_bounds():
    assert similarity("a b c", "a b c") == 1.0 and similarity("a b", "c d") == 0.0 and similarity("", "") == 0.0
    assert round_robin(three(LineLLM(["x"])), [Turn("Scene", "t")]).name == "Maria Delgado"
