"""
corpus.py — turn a folder of markdown notes into retrievable chunks.

A *chunk* is a window of at most `max_words` words taken from one section, with
the heading path ("Doc title > Section > Subsection") remembered so results can
be cited and so benchmarks can say which section a chunk came from.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

_FENCE = re.compile(r"```.*?```", re.S)
_MATH_BLOCK = re.compile(r"\$\$.*?\$\$", re.S)
_HTML = re.compile(r"<[^>]+>")
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_HEADING = re.compile(r"^(#{1,4})\s+(.*\S)\s*$")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


@dataclass(frozen=True)
class Chunk:
    """One retrievable passage."""

    id: int
    doc: str            # file stem, e.g. "12_classification_metrics"
    heading: str        # " > "-joined heading path
    text: str


def clean_markdown(text: str, keep_code: bool = False) -> str:
    """
    Strip markup that is noise for retrieval: images, html, link targets, display
    math and (by default) fenced code. Inline math and inline code are kept as
    plain text because notation like `log-loss` or `R^2` is often the query term.
    """
    if not keep_code:
        text = _FENCE.sub(" ", text)
    text = _MATH_BLOCK.sub(" ", text)
    text = _IMAGE.sub(" ", text)
    text = _LINK.sub(r"\1", text)
    text = _HTML.sub(" ", text)
    text = re.sub(r"[*_`>#|]+", " ", text)         # emphasis, quotes, table pipes
    return re.sub(r"\s+", " ", text).strip()


def sentences(text: str) -> List[str]:
    """Split cleaned text into sentences (a simple rule; good enough for lecture notes)."""
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def split_sections(markdown: str) -> List[Tuple[str, str]]:
    """Return [(heading_path, raw_body)] for each heading in the document. Code fences are respected."""
    sections: List[Tuple[str, str]] = []
    path: List[Optional[str]] = [None] * 4
    body: List[str] = []
    current = ""
    in_fence = False

    def flush() -> None:
        if body:
            sections.append((current, "\n".join(body)))
        body.clear()

    for line in markdown.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        m = None if in_fence else _HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))
            path[level - 1] = clean_markdown(m.group(2))
            for deeper in range(level, 4):
                path[deeper] = None
            current = " > ".join(p for p in path if p)
        else:
            body.append(line)
    flush()
    return sections


def window(words: List[str], max_words: int, overlap: float) -> Iterable[List[str]]:
    """Slide a window over `words`; the last window is kept even if short, unless it is only overlap."""
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    step = max(1, int(max_words * (1 - overlap)))
    for start in range(0, max(len(words), 1), step):
        piece = words[start:start + max_words]
        if piece:
            yield piece
        if start + max_words >= len(words):
            break


def build_chunks(
    root: Path,
    max_words: int = 200,
    overlap: float = 0.2,
    keep_code: bool = False,
    glob: str = "*.md",
    drop_sentences: Optional[set] = None,
) -> List[Chunk]:
    """
    Read every markdown file under `root` and return chunks.

    :param drop_sentences: sentences (exact cleaned strings) to delete from the
        text before chunking. The synthetic benchmark uses this to hold queries
        out of the index.
    """
    root = Path(root)
    files = sorted(root.glob(glob))
    if not files:
        raise FileNotFoundError(f"no markdown files matching {glob!r} in {root}")
    chunks: List[Chunk] = []
    for path in files:
        for heading, raw in split_sections(path.read_text(encoding="utf-8")):
            text = clean_markdown(raw, keep_code=keep_code)
            if drop_sentences:
                text = " ".join(s for s in sentences(text) if s not in drop_sentences)
            words = text.split()
            if len(words) < 8:          # headings with no real prose (tables of contents, link lists)
                continue
            for piece in window(words, max_words, overlap):
                chunks.append(Chunk(id=len(chunks), doc=path.stem, heading=heading, text=" ".join(piece)))
    return chunks
