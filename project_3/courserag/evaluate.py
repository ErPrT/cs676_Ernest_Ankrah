"""
evaluate.py — benchmarks, metrics and bootstrap confidence intervals.

    uv run python -m courserag.evaluate --docs ../pace-u-cs676/docs --out results

Two benchmarks, because each fails differently:

  synthetic  held-out sentences from the notes, removed from the index, used as
             queries. Many queries, cheap, but vocabulary overlaps the answer, so
             it favours lexical methods and is probably too easy.
  natural    24 hand-written, paraphrased questions (questions.py). Realistic, but
             small and labelled by one person.

Relevance is at SECTION level (doc + heading), so different chunk sizes are
comparable. Metrics: Recall@k (any relevant chunk in the top k), MRR, and
doc-level Recall@1 (right file). Confidence intervals: percentile bootstrap over
queries (Session 05), 2000 resamples.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .corpus import Chunk, build_chunks, clean_markdown, sentences, split_sections
from .questions import QUESTIONS
from .retrievers import RETRIEVERS, make_retriever

KS = (1, 3, 5, 10)
SEED = 676
N_BOOT = 2000


# ---- benchmark construction -------------------------------------------------

Query = Tuple[str, str, str]   # (text, doc, heading)  — heading "" means "any section of doc"


def make_synthetic(root: Path, holdout_frac: float = 0.2, n_queries: int = 400, seed: int = SEED) -> Tuple[set, List[Query]]:
    """
    Choose held-out sentences. Returns (drop_set, queries): the sentences to remove
    from the index, and up to `n_queries` of them as (sentence, doc, heading).
    Eligible sentences are 10–45 words with few digits and no URLs, so queries are
    prose rather than table rows or links.
    """
    rng = random.Random(seed)
    eligible: List[Query] = []
    for path in sorted(Path(root).glob("*.md")):
        for heading, raw in split_sections(path.read_text(encoding="utf-8")):
            for s in sentences(clean_markdown(raw)):
                n = len(s.split())
                digits = sum(ch.isdigit() for ch in s) / max(len(s), 1)
                if 10 <= n <= 45 and digits < 0.1 and "http" not in s:
                    eligible.append((s, path.stem, heading))
    rng.shuffle(eligible)
    held = eligible[: int(len(eligible) * holdout_frac)]
    return {q[0] for q in held}, held[:n_queries]


def relevant_sets(chunks: Sequence[Chunk], queries: Sequence[Query], regex_mode: bool = False,
                  docs: Sequence[str] = ()) -> Tuple[List[set], List[set]]:
    """For each query: (set of relevant chunk ids at section level, set at doc level)."""
    section, doc_level = [], []
    for i, q in enumerate(queries):
        _, doc, heading = q
        if regex_mode:       # natural questions: doc is a prefix, heading is a regex
            sec = {c.id for c in chunks if c.doc.startswith(doc) and re.search(heading, c.heading, re.I)}
            dl = {c.id for c in chunks if c.doc.startswith(doc)}
        else:                # synthetic: exact doc + heading
            sec = {c.id for c in chunks if c.doc == doc and c.heading == heading}
            dl = {c.id for c in chunks if c.doc == doc}
        section.append(sec)
        doc_level.append(dl)
    return section, doc_level


# ---- metrics ------------------------------------------------------------------

def first_hit_rank(ranking: np.ndarray, relevant: set) -> int:
    """1-based rank of the first relevant chunk, or len+1 if none (cannot happen with full rankings)."""
    for pos, idx in enumerate(ranking, 1):
        if int(idx) in relevant:
            return pos
    return len(ranking) + 1


def per_query_metrics(retriever, queries: Sequence[Query], sec: Sequence[set], doc: Sequence[set]) -> Dict[str, np.ndarray]:
    """Arrays with one entry per query: hit@k for k in KS, reciprocal rank, doc-level hit@1."""
    out = {f"R@{k}": [] for k in KS}
    out["MRR"], out["docR@1"] = [], []
    for (text, _, _), s, d in zip(queries, sec, doc):
        ranking = retriever.ranking(text)
        r = first_hit_rank(ranking, s)
        for k in KS:
            out[f"R@{k}"].append(float(r <= k))
        out["MRR"].append(1.0 / r)
        out["docR@1"].append(float(int(ranking[0]) in d))
    return {k: np.array(v) for k, v in out.items()}


def bootstrap_ci(values: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> Tuple[float, float, float]:
    """(mean, lo, hi): percentile bootstrap 95% interval for the mean over queries."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> Tuple[float, float, float]:
    """Bootstrap interval for mean(a - b) on the SAME queries. If it excludes 0, the gap is unlikely to be query-sampling noise."""
    return bootstrap_ci(a - b, n_boot, seed)


# ---- experiments --------------------------------------------------------------

def run(docs: Path, out: Path, chunk_sizes=(100, 200, 400)) -> Dict:
    docs = Path(docs)
    drop, synth = make_synthetic(docs)
    nat: List[Query] = [(q, d, h) for q, d, h in QUESTIONS]
    results: Dict = {"config": {"seed": SEED, "n_boot": N_BOOT, "chunk_sizes": list(chunk_sizes),
                                "n_synthetic": len(synth), "n_natural": len(nat), "n_heldout_sentences": len(drop)},
                     "runs": {}}
    per_query: Dict[str, Dict[str, np.ndarray]] = {}

    for size in chunk_sizes:
        for bench, queries, mode in (("synthetic", synth, False), ("natural", nat, True)):
            # synthetic: held-out sentences are removed from the index; natural: full index
            chunks = build_chunks(docs, max_words=size, drop_sentences=drop if bench == "synthetic" else None)
            if bench == "synthetic":   # drop queries whose section no longer exists in the index
                keep = {(c.doc, c.heading) for c in chunks}
                queries = [q for q in queries if (q[1], q[2]) in keep]
            sec, dl = relevant_sets(chunks, queries, regex_mode=mode)
            if mode:
                assert all(sec), "a natural question has no relevant chunk; fix questions.py"
            for name in RETRIEVERS:
                t0 = time.time()
                retr = make_retriever(name, chunks)
                m = per_query_metrics(retr, queries, sec, dl)
                key = f"{bench}|{size}|{name}"
                per_query[key] = m
                results["runs"][key] = {met: dict(zip(("mean", "lo", "hi"), bootstrap_ci(v))) for met, v in m.items()}
                results["runs"][key]["n_queries"] = len(queries)
                results["runs"][key]["n_chunks"] = len(chunks)
                results["runs"][key]["seconds"] = round(time.time() - t0, 2)

    # paired comparisons at the best-looking chunk size is a forking path; report all sizes and name them as such
    results["paired"] = {}
    for bench in ("synthetic", "natural"):
        for size in chunk_sizes:
            for a, b in (("bm25", "tfidf"), ("lsa", "bm25"), ("hybrid", "bm25"), ("hybrid", "lsa")):
                d = paired_diff_ci(per_query[f"{bench}|{size}|{a}"]["MRR"], per_query[f"{bench}|{size}|{b}"]["MRR"])
                results["paired"][f"{bench}|{size}|{a}-{b}"] = dict(zip(("mean", "lo", "hi"), d))

    # ablation: keep fenced code in the index (200-word chunks, natural questions)
    code_chunks = build_chunks(docs, max_words=200, keep_code=True)
    sec, dl = relevant_sets(code_chunks, nat, regex_mode=True)
    results["ablation_keep_code"] = {}
    for name in ("bm25", "hybrid"):
        m = per_query_metrics(make_retriever(name, code_chunks), nat, sec, dl)
        results["ablation_keep_code"][name] = {met: dict(zip(("mean", "lo", "hi"), bootstrap_ci(v))) for met, v in m.items()}

    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    (out / "RESULTS.md").write_text(render_markdown(results), encoding="utf-8")
    return results


def _fmt(d: Dict[str, float]) -> str:
    return f"{d['mean']:.2f} [{d['lo']:.2f}, {d['hi']:.2f}]"


def render_markdown(res: Dict) -> str:
    cfg = res["config"]
    lines = [f"# Results\n\nseed={cfg['seed']}, bootstrap resamples={cfg['n_boot']}; "
             f"synthetic queries={cfg['n_synthetic']}, natural questions={cfg['n_natural']}. Cells: mean [95% bootstrap CI].\n"]
    for bench in ("synthetic", "natural"):
        for size in cfg["chunk_sizes"]:
            rows = [(k.split("|")[2], v) for k, v in res["runs"].items() if k.startswith(f"{bench}|{size}|")]
            n = rows[0][1]["n_queries"]
            lines.append(f"\n## {bench}, chunk = {size} words (n={n} queries, {rows[0][1]['n_chunks']} chunks)\n")
            lines.append("| retriever | R@1 | R@3 | R@5 | R@10 | MRR | doc R@1 |\n|---|---|---|---|---|---|---|")
            for name, v in rows:
                lines.append(f"| {name} | " + " | ".join(_fmt(v[m]) for m in ("R@1", "R@3", "R@5", "R@10", "MRR", "docR@1")) + " |")
    lines.append("\n## Paired MRR differences (A − B, same queries)\n\n| benchmark | chunk | A − B | mean diff [95% CI] |\n|---|---|---|---|")
    for k, v in res["paired"].items():
        bench, size, pair = k.split("|")
        lines.append(f"| {bench} | {size} | {pair} | {_fmt(v)} |")
    lines.append("\n## Ablation: keep fenced code in the index (natural, 200 words)\n\n| retriever | R@1 | R@5 | MRR |\n|---|---|---|---|")
    for name, v in res["ablation_keep_code"].items():
        lines.append(f"| {name} | {_fmt(v['R@1'])} | {_fmt(v['R@5'])} | {_fmt(v['MRR'])} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", required=True, type=Path, help="folder with the course markdown notes")
    ap.add_argument("--out", default=Path("results"), type=Path)
    args = ap.parse_args()
    res = run(args.docs, args.out)
    print((args.out / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()
