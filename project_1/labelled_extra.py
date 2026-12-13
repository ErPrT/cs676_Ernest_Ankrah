"""
labelled_extra.py — 56 additional labelled URLs, used to FIT the structural model.

IMPORTANT, read before trusting any number that comes from this file:

* The labels are one person's judgment (written in one sitting, before the model
  was fitted), exactly like the 24 in evaluate.py. They are a starting point to
  argue with, not ground truth. Edit them if you disagree and re-run fit_model.py.
* Domains here deliberately do NOT overlap with DOMAIN_SCORES or with the 24 URLs
  in evaluate.py, so evaluate.py stays a genuine held-out test for weights fitted
  on this file.
* The paths are illustrative ("example" style) rather than real article URLs; the
  scorer never fetches them in rules-only mode.
"""

from typing import List, Tuple

# (url, expected_score, why_this_label)
EXTRA_LABELLED_URLS: List[Tuple[str, float, str]] = [
    # --- primary / government / intergovernmental ---------------------------
    ("https://www.cdc.gov/flu/about/index.html", 0.92, "national public-health agency"),
    ("https://www.nih.gov/news-events/news-releases/example", 0.90, "national research agency"),
    ("https://www.nasa.gov/missions/example/", 0.90, "space agency, primary source"),
    ("https://www.ons.gov.uk/economy/inflationandpriceindices/example", 0.92, "national statistics office"),
    ("https://www.gov.uk/government/publications/example", 0.88, "government publication"),
    ("https://www.un.org/en/global-issues/example", 0.85, "intergovernmental body"),
    ("https://www.worldbank.org/en/publication/example", 0.88, "primary economic data publisher"),
    ("https://www.oecd.org/en/publications/example.html", 0.88, "primary economic data publisher"),
    ("https://european-union.europa.eu/example_en", 0.86, "EU institutional site"),
    # --- peer-reviewed publishers -------------------------------------------
    ("https://www.bmj.com/content/372/bmj.n71", 0.93, "peer-reviewed medical journal"),
    ("https://www.cell.com/cell/fulltext/S0092-8674(20)30229-4", 0.93, "peer-reviewed journal"),
    ("https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0000000", 0.85, "open-access peer-reviewed"),
    ("https://www.sciencedirect.com/science/article/pii/S0000000000000000", 0.88, "publisher platform, peer-reviewed"),
    ("https://link.springer.com/article/10.1007/s00000-000-0000-0", 0.88, "publisher platform, peer-reviewed"),
    ("https://ieeexplore.ieee.org/document/9000000", 0.88, "engineering society library"),
    ("https://dl.acm.org/doi/10.1145/0000000.0000000", 0.88, "computing society library"),
    ("https://www.ncbi.nlm.nih.gov/pmc/articles/PMC0000000/", 0.88, "archive of peer-reviewed full text"),
    ("https://onlinelibrary.wiley.com/doi/10.1002/example", 0.88, "publisher platform, peer-reviewed"),
    # --- preprints ----------------------------------------------------------
    ("https://papers.ssrn.com/sol3/papers.cfm?abstract_id=0000000", 0.50, "working-paper repository, no review"),
    ("https://www.medrxiv.org/content/10.1101/2021.01.01.00000000v1", 0.48, "medical preprint, no review"),
    ("https://osf.io/preprints/psyarxiv/abcde", 0.45, "preprint, no review"),
    # --- universities -------------------------------------------------------
    ("https://news.harvard.edu/gazette/story/2024/01/example/", 0.80, "university press office, institutionally edited"),
    ("https://www.mit.edu/research/example", 0.82, "university research page"),
    ("https://cs.stanford.edu/~jdoe/notes.html", 0.35, "personal page on a university server"),
    ("https://www.cs.example.edu/people/students/jsmith/index.html", 0.30, "student homepage on a university server"),
    ("https://ox.ac.uk/research/example", 0.82, "university research page"),
    # --- mainstream press ---------------------------------------------------
    ("https://www.theguardian.com/world/2024/jan/01/example", 0.78, "national newspaper, corrections policy"),
    ("https://www.washingtonpost.com/world/2024/01/01/example/", 0.78, "national newspaper"),
    ("https://www.economist.com/briefing/2024/01/01/example", 0.82, "weekly with editorial standards"),
    ("https://www.ft.com/content/00000000-0000-0000-0000-000000000000", 0.82, "financial newspaper"),
    ("https://www.bloomberg.com/news/articles/2024-01-01/example", 0.80, "financial newswire"),
    ("https://www.cnn.com/2024/01/01/world/example/index.html", 0.68, "large broadcaster, mixed rigor"),
    ("https://www.buzzfeed.com/example/10-things-you-wont-believe", 0.30, "listicle / entertainment"),
    ("https://www.forbes.com/sites/someone/2024/01/01/example/", 0.40, "contributor network, light editing"),
    ("https://www.nytimes.com/2024/01/01/opinion/example.html", 0.60, "reputable outlet but opinion piece"),
    ("https://blogs.example-paper.com/opinion/some-take", 0.35, "blog subdomain of a publisher, opinion"),
    # --- reference / technical ----------------------------------------------
    ("https://docs.python.org/3/library/json.html", 0.80, "authoritative docs for its own language"),
    ("https://developer.mozilla.org/en-US/docs/Web/HTTP", 0.80, "curated technical reference"),
    ("https://www.mayoclinic.org/diseases-conditions/example/symptoms-causes/syc-0000", 0.86, "clinical institution, editorial review"),
    ("https://www.healthline.com/nutrition/example", 0.55, "commercial health publisher"),
    ("https://www.investopedia.com/terms/e/example.asp", 0.62, "commercial reference"),
    ("https://openai.com/research/example", 0.62, "primary but self-interested company research"),
    ("https://github.com/someone/project/issues/12", 0.40, "user-generated, primary for the code"),
    ("https://news.ycombinator.com/item?id=00000000", 0.28, "link aggregator comment thread"),
    # --- user-generated / social --------------------------------------------
    ("https://someone.tumblr.com/post/123456", 0.15, "personal microblog"),
    ("https://www.facebook.com/somepage/posts/123", 0.15, "social post"),
    ("https://www.youtube.com/watch?v=abcdefghijk", 0.30, "video platform, variable"),
    ("https://someone.github.io/notes/post.html", 0.30, "personal site on a hosting platform"),
    ("https://sites.google.com/view/my-research-notes", 0.20, "self-published site builder"),
    ("https://www.linkedin.com/pulse/example-article-someone", 0.30, "self-published professional posts"),
    ("https://dev.to/someone/example-post-1a2b", 0.35, "community blogging platform"),
    # --- promotional / low quality -------------------------------------------
    ("https://www.prnewswire.com/news-releases/example-301000000.html", 0.30, "paid press-release distribution"),
    ("http://miracle-cure-news.biz/doctors-hate-this-trick", 0.03, "clickbait health claims, throwaway TLD, insecure"),
    ("http://news-today-247.top/breaking/shocking-secret-exposed", 0.05, "clickbait, throwaway TLD, insecure"),
    ("https://www.infowars.com/posts/example", 0.05, "known conspiracy outlet"),
    ("https://www.naturalnews.com/2024-01-01-example.html", 0.05, "known health-misinformation outlet"),
]
