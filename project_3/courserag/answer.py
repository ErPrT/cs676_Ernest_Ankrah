"""
answer.py — turn retrieved chunks into an answer with citations.

Two modes:

  extractive (default, offline, free): pick the sentences from the top chunks that
      best match the query (BM25 over sentences) and quote them with their source.
      Cannot hallucinate, but also cannot paraphrase or combine facts.
  llm (optional, needs ANTHROPIC_API_KEY and `pip install anthropic`): give the
      top chunks to Claude and ask for an answer that uses only them.
      NOT VERIFIED against the live API in this submission.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence

from .corpus import Chunk, sentences
from .retrievers import BM25Retriever, Retriever


@dataclass
class Answer:
    text: str
    sources: List[str]          # "doc > heading" for each chunk used, in rank order
    used_llm: bool = False


def _cite(c: Chunk) -> str:
    return f"{c.doc} > {c.heading}" if c.heading else c.doc


def extractive_answer(query: str, retriever: Retriever, chunks: Sequence[Chunk], k_chunks: int = 3, n_sentences: int = 2) -> Answer:
    """Quote the `n_sentences` best-matching sentences from the top `k_chunks` chunks."""
    hits = retriever.search(query, k=k_chunks)
    if not hits or hits[0][1] <= 0:
        return Answer("I could not find anything relevant in the notes.", [])
    pool: List[Chunk] = []
    for idx, _ in hits:
        for s in sentences(chunks[idx].text):
            pool.append(Chunk(id=len(pool), doc=chunks[idx].doc, heading=chunks[idx].heading, text=s))
    if not pool:
        return Answer("I could not find anything relevant in the notes.", [])
    ranked = BM25Retriever(pool).search(query, k=n_sentences)
    ranked = [(i, s) for i, s in ranked if s > 0] or [(0, 0.0)]
    picked = [pool[i] for i, _ in ranked]
    text = " ".join(c.text for c in picked)
    sources = []
    for c in picked:
        cite = _cite(c)
        if cite not in sources:
            sources.append(cite)
    return Answer(text, sources)


_SYSTEM = ("You answer questions about a course's lecture notes. Use ONLY the passages provided. "
           "If they do not contain the answer, say so. Cite passages as [1], [2] by number. Keep it under 120 words.")


def llm_answer(query: str, retriever: Retriever, chunks: Sequence[Chunk], k_chunks: int = 4, model: str = "claude-haiku-4-5",
               client: Optional[object] = None) -> Answer:
    """Retrieve, then ask Claude to answer from the passages only. `client` can be injected for testing."""
    hits = retriever.search(query, k=k_chunks)
    passages = [chunks[i] for i, _ in hits]
    if client is None:
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set; use the default extractive mode or set a key.")
        import anthropic

        client = anthropic.Anthropic()
    context = "\n\n".join(f"[{n}] ({_cite(c)})\n{c.text}" for n, c in enumerate(passages, 1))
    resp = client.messages.create(model=model, max_tokens=400, system=_SYSTEM,
                                  messages=[{"role": "user", "content": f"Passages:\n{context}\n\nQuestion: {query}"}])
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
    return Answer(text, [_cite(c) for c in passages], used_llm=True)
