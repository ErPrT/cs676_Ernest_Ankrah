"""Command line: `courserag ask --docs DIR "question"` and `courserag eval --docs DIR`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .answer import extractive_answer, llm_answer
from .corpus import build_chunks
from .retrievers import RETRIEVERS, make_retriever


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="courserag", description="Ask questions of a folder of markdown notes.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ask = sub.add_parser("ask", help="answer one question with citations")
    ask.add_argument("question")
    ask.add_argument("--docs", required=True, type=Path)
    ask.add_argument("--retriever", default="hybrid", choices=[r for r in RETRIEVERS if r != "random"])
    ask.add_argument("--chunk-words", type=int, default=200)
    ask.add_argument("--llm", action="store_true", help="answer with Claude from the retrieved passages (needs ANTHROPIC_API_KEY)")

    ev = sub.add_parser("eval", help="run the benchmarks and write results/")
    ev.add_argument("--docs", required=True, type=Path)
    ev.add_argument("--out", type=Path, default=Path("results"))

    args = ap.parse_args(argv)
    try:
        if args.cmd == "eval":
            from .evaluate import run
            run(args.docs, args.out)
            print(f"wrote {args.out}/RESULTS.md and results.json")
            return 0
        chunks = build_chunks(args.docs, max_words=args.chunk_words)
        retriever = make_retriever(args.retriever, chunks)
        answer = llm_answer(args.question, retriever, chunks) if args.llm else extractive_answer(args.question, retriever, chunks)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(answer.text)
    for s in answer.sources:
        print(f"  source: {s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
