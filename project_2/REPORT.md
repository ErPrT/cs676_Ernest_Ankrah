# Project 2 Report — PersonaForge 0.2.0

> **Read this first: nothing here was run against a real model.** I had no Anthropic API key, so every transcript below was produced by the package's own offline stub (`DemoLLM`) through the real orchestrator, tools, conversation loop and observer. That exercises all of the new *machinery*; it says nothing about how Claude actually behaves in these roles. `ClaudeLLM.complete_with_tools` is written to the documented Messages API shape but is **unverified against the live API**. To regenerate the transcript with real Claude: `cp .env.example .env`, add your key, `uv run main.py`, and repeat the session in Section 3.

## 1. What changed and why

I chose three of the five suggested extensions, going deep on the first.

| # | Extension | Where | Status |
|---|---|---|---|
| 1 | **LLM tool use replaces the regex router** | `orchestrator.py`, `tools.py`, `llm.py` | Built, tested offline; live API path unverified |
| 3 | **Dynamic turn-taking** | `conversation.py` | Built, tested |
| 4 | **Observer agent** | `observer.py` | Built, tested |

(Extension 5 is partly covered: `__all__` exports, `CHANGELOG.md` and a version bump to 0.2.0. Extension 2, persistent memory, is not implemented.)

### 1.1 Tool-use router
The baseline matched regexes in a fixed order, so "list the personas then have them talk" only listed. Now `Orchestrator.handle` runs a loop: send the user message plus five tool schemas → the model returns `tool_use` blocks → `ToolBox.run` executes them → results go back as `tool_result` blocks → repeat until the model answers in text, calls `ask_user`, or `MAX_TOOL_ROUNDS = 6` is hit.

Design decisions:
* **Tools never raise into the loop.** Bad arguments, unknown tools, missing personas and API failures return an `is_error` result the model can read and recover from. Tested with malformed inputs.
* **Refuse to guess.** The baseline silently took the first two personas. `start_conversation` now errors when participants are omitted and the number of personas is not exactly two, listing who exists so the model can ask. `create_persona` with an empty description errors instead of inventing one.
* **Cost guards.** `turns` is clamped to 2–30 inside the tool, so a confused model cannot request 10,000 calls. History is bounded to the last 8 exchanges, trimmed on exchange boundaries so a `tool_use` is never separated from its `tool_result` (the API rejects that).
* **Graceful degradation.** If the tool loop raises (API down, bad response), the old regex router answers instead and the UI shows that the fallback was used. A plain `LLM` without `complete_with_tools` uses the regex router directly, so all original tests still pass.
* **Why a provider-neutral `ToolTurn`.** The orchestrator never touches Anthropic response objects; `ScriptedToolLLM` can therefore replay exact tool sequences in tests.

### 1.2 Dynamic turn-taking
`run_conversation(..., next_speaker=addressed_next_speaker, stop_early=True)`. The policy is a rule, not a model call (zero extra cost): if the last line addresses someone by name part, they answer; otherwise whoever has been silent longest; never the same speaker twice. `stop_early` ends on mutual goodbyes or when the last two pairs of lines repeat (Jaccard > 0.9). Why a rule: a model-based selector would add one call per turn on top of the speaking call; I judged addressing-by-name to capture most of the benefit. Round-robin remains the default.

Fixes made on the way: an API failure now retries once and then returns the partial conversation with `ended_reason` set (it used to raise and lose everything); transcripts are timestamped instead of overwriting `conversation.md`.

### 1.3 Observer
`observe(conversation, llm)` returns a summary (model-written when possible, heuristic otherwise), talk share, and flags: character breaks, stage directions, repetition, one-sided talk, failed turns, early errors. The heuristics are deliberately narrow regexes so "I'm an assistant manager" is not flagged.

## 2. Tests

`uv run pytest` → **83 passed** (41 original, 42 new), all offline in under 0.2 s. Coverage (`pytest-cov`): **84% overall**; conversation.py 98%, observer.py 99%, orchestrator.py 98%, tools.py 91%, llm.py 84%. **`cli.py` and `ui.py` are 0%** (not unit tested; exercised only by the manual run below) and the live `ClaudeLLM` methods are uncovered.

One original test (`test_conversation_runs_with_two_personas`) asserted that the transcript is written to `<persona_dir>/conversation.md`. I changed that deliberately and updated the test, for the reason in 4.1.

## 3. Saved transcript with commentary (OFFLINE STUB, not Claude)

Produced with `uv run main.py --offline`, typing the lines after `you ›`:

```text
you › 
stage › Created 'Patient With Chronic Back Pain Who Distr' (role: patient). Summary: a demo persona         
generated in offline mode                                                                           
  · wrote /tmp/pf_demo/patient-with-chronic-back-pain-who-distr.md

you › 
stage › description is empty. Ask the user what kind of person to create.                                   

you › 
stage › Created 'Doctor Who Is Direct And Running Forty M' (role: doctor). Summary: a demo persona generated
in offline mode                                                                                     
  · wrote /tmp/pf_demo/doctor-who-is-direct-and-running-forty-m.md

you › 
── conversation: the mri results ──

Doctor Who Is Direct And Running Forty M: Thank you, that is useful. I would like to run a couple of
tests.
Patient With Chronic Back Pain Who Distr: Whatever you think is best, doctor. I just want to feel 
normal again.
Doctor Who Is Direct And Running Forty M: I understand. Could you tell me more about when the 
symptoms started?
Patient With Chronic Back Pain Who Distr: That has been going on for about three weeks now, mostly 
in the mornings.
Doctor Who Is Direct And Running Forty M: Have you noticed anything that makes it better or worse?
Patient With Chronic Back Pain Who Distr: Coffee seems to make it worse, and lying down helps a 
little.

stage › Done.                                                                                               
  · wrote /tmp/pf_demo/transcripts/conversation-20261213-023314-026767.md

you › 
stage › Summary: Offline observer: a short exchange took place; no model was consulted for this summary.    
Talk share: Doctor Who Is Direct And Running Forty M 48%, Patient With Chronic Back Pain Who Distr  
52% Flags: none (heuristics only; they miss subtle character drift)                                 

you › bye
```

Commentary:
1. **Request 1** works end to end: tool call → persona file written. The persona's name is the first 40 characters of my sentence — an artefact of the stub, which a real model would not do.
2. **Request 2 ("create a persona", no details)** correctly produced an error rather than an invented persona. With real Claude I expect `ask_user`; the stub can only relay the error text.
3. **Request 4** is the multi-step case the regex router could not do: it listed the personas, then ran a six-turn conversation, in one request. The header shows the topic correctly stripped of "for 6 turns freely".
4. **The dialogue is nonsense on purpose** (canned lines; the doctor opens with "Thank you, that is useful" before anyone has said anything). It proves the plumbing, not character quality.
5. **Request 5** shows the observer report. Note what it says: *"Flags: none"* — about a conversation that makes no sense. See 4.2.

## 4. Failure analysis

### 4.1 Failures actually encountered while building (observed)
1. **Transcripts became personas.** After making transcripts timestamped, `list personas` reported an extra persona called "Unnamed": transcripts lived in the persona folder and `list_personas` parses every `*.md`. Fixed by writing to `<persona_dir>/transcripts/`; regression test added. (The original overwrote one `conversation.md` each time, so the bug was latent there too.)
2. **Planner mis-parses.** My first offline keyword planner treated "observe the conversation" as a request to *start* a conversation, and swallowed "for 6 turns freely" into the topic. Fixed. This is the same class of failure as the regex router — it is the reason the real router is a model.
3. **Offline "Done."** The stub first answered "Done." even when a tool had errored. Now it relays errors.
4. **A test I wrote was wrong, not the code**: addressing by first name failed because I only matched the *last* name part; fixed by matching any name part longer than two letters.

### 4.2 Limits of the system (by construction; verified only on the stub)
* **The observer gives false assurance.** Its checks are string patterns. On the stub's incoherent dialogue it reported no flags. It cannot detect a character who stays polite but changes their opinion, lost threads, or a doctor who ignores the patient's question. The `clean` property should be read as "no *pattern* matched", not "good". A judge model with a rubric would be the next step.
* **Dynamic turn-taking is name-based.** Two characters who never name each other fall back to "silent longest", which with two agents is round-robin; a character addressed by a nickname is missed; a character who names *themselves* is handled (tested) but one who names a third party mid-sentence ("I told Priya yesterday…") will wrongly hand her the floor.
* **Early stopping can cut a conversation off.** "See you later" from both sides ends it even if one meant it figuratively.
* **Name matching in `find_persona` is still crude** (substring), and two personas with the same name overwrite each other's file.
* **Unrealised risks with a real model (expectations, not observations):** characters breaking role under long contexts; the model choosing to chain many tools; each user request costing up to 6 model calls plus one per dialogue turn. Cost model for planning: calls per request ≈ (tool rounds ≤ 6) + (turns ≤ 30) + (1 per persona created); worst case 36+ calls, typical (1 round, 6 turns) ≈ 8.
* **Memory (extension 2) was not built**: agents still remember nothing across conversations, and the orchestrator remembers only the last 8 exchanges.

## 5. Not done / needs you
* Run against the live API (transcript, `complete_with_tools` correctness, cost figures).
* Public deployment (bonus), and any Gradio/Streamlit front end.
* `cli.py` / `ui.py` tests.
