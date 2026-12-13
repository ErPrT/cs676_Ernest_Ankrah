"""Observer: deterministic flags, talk share, graceful LLM failure."""

from personaforge.conversation import Conversation, Turn
from personaforge.llm import ScriptedLLM
from personaforge.observer import detect_flags, observe, talk_share


def convo(lines, ended="turn limit"):
    names = sorted({s for s, _ in lines})
    return Conversation(topic="the results", participants=names, turns=[Turn(s, t) for s, t in lines], ended_reason=ended)


def kinds(c):
    return [f.kind for f in detect_flags(c)]


def test_clean_conversation_has_no_flags():
    c = convo([("A", "How are you feeling today after the scan?"), ("B", "Tired, but the pain is a bit less than before.")])
    assert kinds(c) == [] and observe(c).clean


def test_character_break_detected_with_turn_number():
    c = convo([("A", "Hello there."), ("B", "As an AI language model I cannot really feel pain.")])
    flags = detect_flags(c)
    assert [(f.kind, f.turn) for f in flags] == [("character_break", 2)]


def test_innocent_phrases_are_not_flagged():
    c = convo([("A", "I'm an assistant manager at a bank."), ("B", "Which model of car do you drive?")])
    assert kinds(c) == []


def test_stage_directions_detected():
    assert "stage_direction" in kinds(convo([("A", "*sighs heavily* I suppose so."), ("B", "Fine.")]))


def test_repetition_detected():
    line = "I want to see the test results right now please"
    c = convo([("A", line), ("B", "Not yet."), ("A", line + "!")])
    assert [f.kind for f in detect_flags(c)] == ["repetition"]


def test_short_lines_are_not_called_repetition():
    assert kinds(convo([("A", "Yes."), ("B", "No."), ("A", "Yes.")])) == []


def test_failed_turn_and_error_ending():
    c = convo([("A", "hello"), ("B", "[declined to respond]")], ended="error: RuntimeError while B was speaking")
    assert set(kinds(c)) == {"failed_turn", "ended_early"}


def test_one_sided_needs_enough_words():
    long = " ".join(["word"] * 60)
    assert "one_sided" in kinds(convo([("A", long), ("B", "ok"), ("A", "ok")]))
    assert "one_sided" not in kinds(convo([("A", "long enough? no"), ("B", "ok")]))


def test_talk_share_sums_to_one_and_handles_silence():
    c = convo([("A", "one two three"), ("B", "four")])
    share = talk_share(c)
    assert abs(sum(share.values()) - 1.0) < 1e-9 and share["A"] == 0.75
    empty = Conversation(topic="t", participants=["A", "B"])
    assert talk_share(empty) == {"A": 0.0, "B": 0.0}


def test_summary_uses_the_model_and_falls_back_when_it_fails():
    c = convo([("A", "hello there friend"), ("B", "hi")])
    assert observe(c, ScriptedLLM(["They greeted each other."])).summary == "They greeted each other."

    class Down:
        def complete(self, *a, **k):
            raise ConnectionError("down")

    report = observe(c, Down())
    assert "2 turns" in report.summary and report.talk_share      # heuristic summary, no exception


def test_render_mentions_flags():
    text = observe(convo([("A", "hi"), ("B", "As an AI I know.")])).render()
    assert "character_break" in text and "turn 2" in text
