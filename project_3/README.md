# cs676-courserag — how well do classic retrievers find answers in lecture notes?

CS676 Project 3. A small retrieval system over a folder of markdown lecture notes, plus a **measured comparison** of four retrievers (TF-IDF, BM25, LSA, hybrid rank fusion) on two benchmarks, with bootstrap confidence intervals.

> **Status and honesty notes**
> * Everything in `results/` was run and is reproducible with the commands below (seed 676).
> * **Not done / not verified:** neural embeddings (no model downloads were possible where this was built); the optional Claude answer mode (`--llm`) is tested only with an injected fake client, never against the live API; the extractive answerer was inspected on a few examples but **not evaluated** and often reads poorly (see Limitations).
> * The 24 natural questions and their labels were written by one person in one sitting; n is small, so most differences between retrievers are within noise. That is the main finding, not a footnote.

## What it does
`courserag ask` finds the sections of the notes most relevant to a question and quotes the best sentences with their source section. `courserag eval` re-runs the experiments.

## Why this project
The course covers resampling and the bootstrap (Session 05) and model evaluation (Sessions 05, 12), and the capstone suggests RAG. Retrieval quality is the part of RAG you can measure without a paid model, so the project asks a question with a checkable answer: **on a small, technical corpus, does a fancier retriever actually beat plain BM25, and how would we know?**

## Technologies
Python 3.10+, numpy, scikit-learn (TF-IDF, truncated SVD), `uv`, pytest. Optional: `anthropic` for `--llm`.

## How to run
```bash
git clone https://github.com/yiqiao-yin/pace-u-cs676          # the corpus (MIT-licensed course notes); not copied into this repo
cd cs676-courserag
uv sync
uv run pytest                                                   # 24 tests, offline, use a tiny built-in corpus
uv run courserag ask "Why is accuracy misleading?" --docs ../pace-u-cs676/docs
uv run courserag eval --docs ../pace-u-cs676/docs               # writes results/RESULTS.md + results.json (≈5 s)
uv run python scripts/error_analysis.py ../pace-u-cs676/docs > results/ERRORS.md
```
Note: results in `results/` were produced on the course notes `docs/01…14_*.md` as they stood on the day of the run; if the notes change, numbers will move.

## Method
* **Corpus:** 14 markdown files (~26k words). Split at headings; each section is windowed into chunks of 100/200/400 words with 20% overlap. Fenced code and display math are removed by default.
* **Retrievers** (`courserag/retrievers.py`): `tfidf` (sublinear tf, cosine), `bm25` (own implementation, k1=1.5, b=0.75), `lsa` (TF-IDF → 100-dim truncated SVD, cosine), `hybrid` (reciprocal-rank fusion of BM25 and LSA, k=60), `random` (sanity floor).
* **Benchmarks** (`courserag/evaluate.py`):
  * *synthetic* — 20% of eligible sentences are **held out of the index** and used as queries; the correct answer is the section they came from. 119 queries after filtering.
  * *natural* — 24 hand-written paraphrased questions (`courserag/questions.py`), correct answer = a section whose heading matches a listed pattern.
* **Metrics:** Recall@{1,3,5,10}, MRR, doc-level Recall@1; 95% percentile bootstrap CIs over queries (2000 resamples); paired bootstrap for differences.

## Results (200-word chunks; mean [95% CI]; full tables in `results/RESULTS.md`)

| retriever | synthetic MRR | natural MRR | natural R@1 | natural R@5 |
|---|---|---|---|---|
| random | 0.05 [0.02, 0.08] | 0.06 [0.02, 0.11] | 0.00 | 0.08 |
| tfidf | 0.33 [0.26, 0.40] | 0.78 [0.64, 0.90] | 0.67 [0.46, 0.83] | 0.88 [0.75, 1.00] |
| bm25 | 0.33 [0.26, 0.40] | 0.77 [0.63, 0.89] | 0.62 [0.42, 0.79] | 0.96 [0.88, 1.00] |
| lsa | 0.32 [0.26, 0.39] | 0.71 [0.57, 0.85] | 0.58 [0.38, 0.75] | 0.88 [0.75, 1.00] |
| hybrid | 0.33 [0.27, 0.40] | 0.78 [0.65, 0.90] | 0.67 [0.46, 0.83] | 0.92 [0.79, 1.00] |

## Conclusions
1. **Every real retriever is far above random, and they are statistically indistinguishable from each other here.** Of 24 paired MRR comparisons (12 per benchmark: 3 chunk sizes × 4 retriever pairs), 21 bootstrap intervals contain 0. The other 3 all involve hybrid vs LSA: two only barely exclude 0 (lower bound ≈ 0.00; e.g. natural, 200 words, +0.07 [0.00, 0.16]) and one has the opposite sign (synthetic, 400 words, −0.02). About one such result is expected by chance in 24 tests at the 5% level, so I would not claim any retriever beats BM25 on this evidence.
2. **The two benchmarks disagree about difficulty:** MRR ≈ 0.33 on held-out sentences vs ≈ 0.75 on natural questions. Section-level labelling is strict for held-out sentences (many sections share vocabulary), while hand-written questions target distinctive sections. Neither number is "the accuracy of RAG over these notes".
3. **Chunk size (100/200/400 words) changed MRR by less than the width of the confidence intervals** (I did not run a formal paired test across chunk sizes), and keeping code in the index lowered hybrid MRR (0.78 → 0.66) without a significant interval.
4. **Failures are mostly vocabulary mismatch**, e.g. "what quantity is minimized to fit a straight line" never says "least squares" (correct section ranked 117th by BM25). See `results/ERRORS.md`.

## Limitations
* No neural/dense embeddings; "semantic" retrieval here means LSA only. This is the largest gap, and the most likely place for a real gain on vocabulary-mismatch failures.
* Tiny, single-annotator natural set; several rank-1 "misses" retrieve a neighbouring section that is arguably also correct (e.g. a chunk about choosing F1 for a question about F1). I did not re-label after seeing results.
* Extractive answers can be messy: sentence splitting on cleaned markdown sometimes merges table rows and bullet lists into one "sentence", and the best-scoring sentence is not always the one that answers. Not evaluated.
* No LLM generation was run, so nothing here measures answer quality or hallucination.

## Reflection (DRAFT — rewrite in your own words before submitting)
*What the project taught, technically:* a metric without an interval is not a result — before computing bootstraps I would have reported "hybrid wins by 0.07" from a single table; with the intervals it is a non-finding. Building an evaluation set is most of the work, and its construction (held-out sentences vs paraphrased questions) can change the headline number by more than any model choice. Writing BM25 and the inverted index by hand made clear why it is hard to beat on a small lexical corpus.
*Challenges:* making queries not appear in the index (hence the global held-out set), keeping relevance definitions comparable across chunk sizes (section level), and being strict about not tuning labels after seeing results.
*What I would do next:* add a sentence-embedding retriever, grow the natural set to ~100 questions with two annotators, and evaluate generated answers for faithfulness.

## Layout
```
courserag/   corpus.py retrievers.py evaluate.py questions.py answer.py cli.py
tests/       24 offline tests on a tiny corpus
scripts/     error_analysis.py
results/     RESULTS.md results.json ERRORS.md
docs/        PROPOSAL.md
```
