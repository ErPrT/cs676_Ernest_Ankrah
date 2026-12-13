"""
tune_weight.py — test RULE_WEIGHT instead of trusting 0.6 (weakness 9).

    uv run python evaluate.py --llm     # needs ANTHROPIC_API_KEY; writes llm_scores.json
    uv run python tune_weight.py        # sweeps RULE_WEIGHT offline from that file

The blend is  final = w * rule + (1 - w) * llm.  This script reports MAE and
band accuracy for w in 0.0 ... 1.0 and the w that minimises MAE. With only 24
labels the optimum is noisy: look at how flat the curve is before reading
anything into the exact minimiser.

NOT RUN in the submitted version — it needs LLM scores, which need a paid key.
"""

import json
import sys

from credibility import score_band

try:
    data = json.load(open("llm_scores.json", encoding="utf-8"))
except FileNotFoundError:
    sys.exit("llm_scores.json not found. Run `uv run python evaluate.py --llm` first (needs ANTHROPIC_API_KEY).")

rows = [(v["label"], v["rule"], v["llm"]) for v in data.values() if v["llm"] is not None]
if not rows:
    sys.exit("No LLM scores in llm_scores.json (the API calls all failed).")

print(f"{len(rows)} URLs with both a rule score and an LLM score\n  w(rule)   MAE   band acc")
best = None
for i in range(0, 11):
    w = i / 10
    errs = [abs(w * r + (1 - w) * l - y) for y, r, l in rows]
    hits = sum(score_band(w * r + (1 - w) * l)[0] == score_band(y)[0] for y, r, l in rows)
    mae = sum(errs) / len(errs)
    print(f"  {w:>5.1f}   {mae:.3f}   {hits / len(rows):.1%}")
    best = min(best or (mae, w), (mae, w))
print(f"\nMAE-minimising RULE_WEIGHT = {best[1]:.1f} (MAE {best[0]:.3f}). Current setting: see credibility.RULE_WEIGHT.")
