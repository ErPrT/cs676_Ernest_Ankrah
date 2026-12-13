"""Tests run on a tiny synthetic corpus written to tmp_path, so they need neither the course notes nor a network."""

import numpy as np
import pytest

from courserag.answer import extractive_answer, llm_answer
from courserag.cli import main
from courserag.corpus import build_chunks, clean_markdown, sentences, split_sections, window
from courserag.evaluate import bootstrap_ci, first_hit_rank, make_synthetic, paired_diff_ci, relevant_sets
from courserag.retrievers import BM25Retriever, HybridRetriever, LsaRetriever, TfidfRetriever, make_retriever, tokenize

NOTES = {
    "01_stats.md": """# Stats

## Accuracy and imbalance
Accuracy is the fraction of correct predictions. When one class is rare, a model that always predicts the majority class
reaches high accuracy while finding no positives at all, so accuracy is misleading for imbalanced problems like fraud.

## The ROC curve
The ROC curve plots the true positive rate against the false positive rate as the decision threshold moves. The area under
this curve summarizes how well a classifier ranks positives above negatives across every possible threshold.
""",
    "02_trees.md": """# Trees

## Gini impurity
Gini impurity measures how mixed the classes are inside a node of a decision tree. A pure node contains a single class
and has impurity zero, while a node split evenly between two classes has the highest impurity possible.

## Clustering
K-means groups unlabeled points into clusters around centroids by alternating between assigning points to the nearest
centroid and recomputing each centroid as the mean of its assigned points until assignments stop changing.
""",
}


@pytest.fixture
def docs(tmp_path):
    for name, text in NOTES.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    return tmp_path


def test_clean_markdown_strips_noise_but_keeps_inline_terms():
    raw = "Intro `log-loss` text.\n```python\nprint(1)\n```\n![img](a.png) See [the docs](http://x.com) <b>now</b> $$x^2$$ done."
    out = clean_markdown(raw)
    assert "print" not in out and "http" not in out and "<b>" not in out and "x^2" not in out
    assert "log-loss" in out and "the docs" in out
    assert "print(1)" in clean_markdown(raw, keep_code=True)


def test_split_sections_tracks_heading_path_and_ignores_headings_in_code():
    md = "# A\n## B\ntext b\n### C\ntext c\n```\n# not a heading\n```\n## D\ntext d"
    heads = [h for h, _ in split_sections(md)]
    assert "A > B" in heads and "A > B > C" in heads and "A > D" in heads
    assert not any("not a heading" in h for h in heads)


def test_window_overlap_and_validation():
    w = list(window(list("abcdefghij"), 4, 0.5))
    assert w[0] == list("abcd") and w[1] == list("cdef") and w[-1][-1] == "j"
    assert list(window([], 4, 0.2)) == []
    with pytest.raises(ValueError):
        list(window(["a"], 0, 0.2))
    with pytest.raises(ValueError):
        list(window(["a"], 5, 1.0))


def test_build_chunks_records_source_and_skips_empty_sections(docs):
    chunks = build_chunks(docs, max_words=30)
    assert {c.doc for c in chunks} == {"01_stats", "02_trees"}
    assert all(c.heading and len(c.text.split()) <= 30 for c in chunks)
    assert [c.id for c in chunks] == list(range(len(chunks)))


def test_build_chunks_errors_on_empty_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_chunks(tmp_path)


def test_drop_sentences_removes_them_from_the_index(docs):
    first = sentences(clean_markdown(NOTES["02_trees.md"].split("## Clustering")[0].split("## Gini impurity")[1]))[0]
    chunks = build_chunks(docs, drop_sentences={first})
    assert all(first not in c.text for c in chunks)


def test_tokenize_stopwords_and_plurals():
    assert tokenize("The metrics of Trees") == ["metric", "tree"]
    assert tokenize("class") == ["class"]          # 'ss' endings are not stripped


@pytest.mark.parametrize("name", ["tfidf", "bm25", "lsa", "hybrid"])
def test_every_retriever_finds_the_obvious_chunk(docs, name):
    chunks = build_chunks(docs, max_words=60)
    r = make_retriever(name, chunks)
    top = chunks[r.search("how mixed are the classes in a decision tree node", k=1)[0][0]]
    assert top.doc == "02_trees" and "Gini" in top.heading


def test_search_handles_unknown_words_and_k_larger_than_corpus(docs):
    chunks = build_chunks(docs, max_words=60)
    r = BM25Retriever(chunks)
    assert len(r.search("zzzzqqq", k=1000)) == len(chunks)     # no match: all zero scores, still returns a ranking
    assert all(s == 0 for _, s in r.search("zzzzqqq", k=3))


def test_bm25_prefers_rarer_terms_and_normalises_length():
    from courserag.corpus import Chunk
    chunks = [Chunk(0, "d", "h", "apple banana " * 3), Chunk(1, "d", "h", "apple cherry"), Chunk(2, "d", "h", "banana banana banana")]
    r = BM25Retriever(chunks)
    assert r.idf["cherry"] > r.idf["apple"]
    assert r.search("cherry", 1)[0][0] == 1


def test_ranking_is_deterministic_with_ties(docs):
    chunks = build_chunks(docs, max_words=60)
    r = TfidfRetriever(chunks)
    assert list(r.ranking("zzz")) == list(range(len(chunks)))   # all ties -> original order


def test_lsa_and_hybrid_construct_on_tiny_corpora(docs):
    chunks = build_chunks(docs, max_words=60)
    assert len(LsaRetriever(chunks, dims=500).scores("tree")) == len(chunks)
    assert len(HybridRetriever([BM25Retriever(chunks), TfidfRetriever(chunks)]).scores("tree")) == len(chunks)


def test_make_retriever_rejects_unknown(docs):
    with pytest.raises(ValueError):
        make_retriever("gpt", build_chunks(docs))


def test_first_hit_rank_and_bootstrap():
    assert first_hit_rank(np.array([3, 1, 2]), {2}) == 3
    assert first_hit_rank(np.array([3, 1]), {9}) == 3
    mean, lo, hi = bootstrap_ci(np.array([1.0, 0.0, 1.0, 1.0]))
    assert lo <= mean <= hi and bootstrap_ci(np.ones(10)) == (1.0, 1.0, 1.0)
    m, lo, hi = paired_diff_ci(np.array([1.0, 1.0, 1.0]), np.array([0.0, 0.0, 0.0]))
    assert m == lo == hi == 1.0


def test_relevance_sets_section_and_regex_modes(docs):
    chunks = build_chunks(docs, max_words=60)
    sec, dl = relevant_sets(chunks, [("q", "02_trees", "Trees > Gini impurity")])
    assert sec[0] and sec[0] <= dl[0]
    sec, _ = relevant_sets(chunks, [("q", "01_", r"ROC")], regex_mode=True)
    assert sec[0] and all(chunks[i].doc == "01_stats" for i in sec[0])


def test_synthetic_benchmark_holds_queries_out_of_the_index(tmp_path):
    body = "\n\n".join(f"## S{i}\n" + " ".join(f"Sentence number {i}{j} says something fairly unique about topic {i}{j}, with enough words to qualify." for j in range(10)) for i in range(6))
    (tmp_path / "a.md").write_text("# T\n" + body, encoding="utf-8")
    drop, queries = make_synthetic(tmp_path, holdout_frac=0.3, n_queries=100)
    assert queries and all(q[0] in drop for q in queries)
    chunks = build_chunks(tmp_path, drop_sentences=drop)
    assert all(q[0] not in c.text for q in queries for c in chunks)
    assert make_synthetic(tmp_path, 0.3, 100)[1] == queries      # same seed, same queries


def test_extractive_answer_cites_and_quotes_the_notes(docs):
    chunks = build_chunks(docs, max_words=60)
    ans = extractive_answer("area under the ROC curve", make_retriever("bm25", chunks), chunks)
    assert "area under" in ans.text and ans.sources and ans.sources[0].startswith("01_stats")


def test_extractive_answer_admits_ignorance(docs):
    chunks = build_chunks(docs, max_words=60)
    ans = extractive_answer("qwertyuiop", make_retriever("bm25", chunks), chunks)
    assert "could not find" in ans.text and ans.sources == []


def test_llm_answer_with_injected_client_sends_only_retrieved_passages(docs):
    chunks = build_chunks(docs, max_words=60)

    class Block:
        type, text = "text", "It is the area under the ROC curve [1]."

    class Client:
        sent = None
        class messages:                          # noqa: N801 - mimics anthropic's attribute
            @staticmethod
            def create(**kw):
                Client.sent = kw
                return type("R", (), {"content": [Block()]})()

    ans = llm_answer("area under the ROC curve", make_retriever("bm25", chunks), chunks, client=Client())
    assert ans.used_llm and "[1]" in ans.text
    assert "Passages:" in Client.sent["messages"][0]["content"] and "ROC" in Client.sent["messages"][0]["content"]
    assert "ONLY" in Client.sent["system"]


def test_llm_answer_without_key_raises_clearly(docs, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    chunks = build_chunks(docs, max_words=60)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        llm_answer("q", make_retriever("bm25", chunks), chunks)


def test_cli_ask_and_errors(docs, capsys, tmp_path):
    assert main(["ask", "how mixed are classes in a tree node", "--docs", str(docs), "--retriever", "bm25"]) == 0
    out = capsys.readouterr().out
    assert "source: 02_trees" in out
    assert main(["ask", "x", "--docs", str(tmp_path / "missing")]) == 2
    assert "error:" in capsys.readouterr().err
