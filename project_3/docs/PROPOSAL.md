# Project 3 proposal — cs676-courserag

**Title:** Do fancier retrievers beat BM25 on course notes? A measured comparison.
**Description:** Build a retrieval system over the CS676 lecture notes and compare TF-IDF, BM25, LSA and a hybrid on synthetic and hand-written benchmarks.
**Objectives:** (1) working retrieval + citation CLI; (2) two benchmarks with bootstrap confidence intervals; (3) an honest account of when differences are real.
**Approach / technologies:** Python, numpy, scikit-learn; heading-aware chunking; BM25 written by hand; Session 05 bootstrap for uncertainty.
**Expected outcomes:** All methods far above random; I expect small, possibly insignificant differences between them on a small lexical corpus.
**Initial work:** corpus loader, retrievers and tests (see commit history).
