"""List the natural questions each retriever misses at rank 1, with what it returned instead.

    uv run python scripts/error_analysis.py /path/to/notes > results/ERRORS.md
"""

import sys
from pathlib import Path

from courserag.corpus import build_chunks
from courserag.evaluate import first_hit_rank, relevant_sets
from courserag.questions import QUESTIONS
from courserag.retrievers import make_retriever

docs = Path(sys.argv[1])
chunks = build_chunks(docs, max_words=200)
sec, _ = relevant_sets(chunks, QUESTIONS, regex_mode=True)
print("# Natural-question misses at rank 1 (200-word chunks)\n")
for name in ("bm25", "hybrid"):
    r = make_retriever(name, chunks)
    print(f"## {name}\n")
    wrong = 0
    for (q, d, h), rel in zip(QUESTIONS, sec):
        ranking = r.ranking(q)
        rank = first_hit_rank(ranking, rel)
        if rank > 1:
            wrong += 1
            top = chunks[int(ranking[0])]
            print(f"- **{q}**\n  - expected: `{d}*` / `{h}`; first correct at rank {rank}\n  - returned: `{top.doc} > {top.heading}`")
    print(f"\n{wrong}/{len(QUESTIONS)} questions missed at rank 1.\n")
