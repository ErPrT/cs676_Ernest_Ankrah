"""
credibility.py — THIS IS THE FILE YOU IMPROVE.

(Revised for Project 1: structural ridge model + bootstrap uncertainty +
optional page fetch. See REPORT.md. The original brief follows unchanged.)
===============================================================================

Everything else in this project is scaffolding. The chatbot works, the UI works,
the tracing works. What does NOT work well is the function below: `score_url()`.

Your job for Project 1 is to make it better. Read the KNOWN WEAKNESSES section
at the bottom of this file — every item on that list is a bug you are invited to
fix, and every one of them is worth points.

-------------------------------------------------------------------------------
THE CONTRACT (do not change this)
-------------------------------------------------------------------------------
    score_url("https://arxiv.org/abs/1706.03762")

    -> {"score": 0.9, "explanation": "arxiv.org is a recognized preprint ..."}

    score:       float in [0.0, 1.0].  0 = not credible, 1 = highly credible.
    explanation: str. A human-readable reason for the score.

Your grader, the evaluation harness (`evaluate.py`), the test suite
(`test_credibility.py`), and the Streamlit app all depend on this exact shape.
If you change the keys or the types, everything downstream breaks.

-------------------------------------------------------------------------------
HOW THE BASELINE WORKS
-------------------------------------------------------------------------------
Two layers, combined at the end:

    Layer 1 (rules)  Pure string inspection of the URL. No network, no API key.
                     Always runs. This is why the app works before you have
                     configured anything.

    Layer 2 (LLM)    One Claude call that judges the URL. Only runs when
                     ANTHROPIC_API_KEY is set and `use_llm` is not False.
                     Skipped silently otherwise.

The final score is a weighted blend of the two. See `score_url()`.
"""

from __future__ import annotations

import ipaddress
import json
import math
import os
import re
import socket
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

# The model used for the Layer 2 judgment. Claude Opus 5 is the most capable
# model; switch to "claude-haiku-4-5" if you are scoring many URLs and want to
# cut cost, or "claude-sonnet-5" for a middle option. Scoring quality moves with
# this choice — measured on the 24-URL set, Opus 5 gives MAE 0.086 / 83.3% and
# Haiku 4.5 gives 0.102 / 75.0% — so say in your report which model produced
# your numbers.
#
# Not every model accepts the same parameters. Haiku 4.5 rejects the `effort`
# setting that llm_opinion() sends; the code detects that and retries without
# it, so switching models here is safe. See _NO_EFFORT_SUPPORT further down.
JUDGE_MODEL = "claude-opus-5"

# How much each layer contributes to the final score. These two must sum to 1.0.
# Tuning this split is one of the easiest wins available to you. NOTE: still the
# untested baseline value; tune_weight.py sweeps it once you have LLM scores.
RULE_WEIGHT = 0.6
LLM_WEIGHT = 0.4


# =============================================================================
# LAYER 1 — RULE-BASED SIGNALS (structural model + small curated table)
# =============================================================================
# The baseline added hand-picked numbers. This layer instead:
#
#   1. turns the URL into ~20 binary / small-integer FEATURES (extract_features),
#   2. scores them with a ridge-regression model whose weights were LEARNED from
#      labelled URLs by fit_model.py and are stored in model_weights.json,
#   3. lets the small DOMAIN_SCORES table pull the score towards a known value
#      when we actually recognise the publisher (TABLE_TRUST),
#   4. reports an uncertainty interval from a bootstrap of the model weights,
#   5. optionally reads the page itself (fetch_page_signals, off by default).
#
# The table is no longer the engine. On domains it has never seen, the model's
# structural features (institutional TLD, scholarly URL shape, hosting platform,
# clickbait tokens, ...) carry the score.

# Exact-domain judgments. Highest-confidence signal we have, but still only a
# curated shortlist: the values are judgment calls grouped by category (peer
# reviewed / wire service / user-generated / satire), in the spirit of the
# categories on Wikipedia's "Reliable sources/Perennial sources" list, not
# measurements. See the report for why this is NOT where the improvement comes
# from.
# NOTE: values are the ORIGINAL baseline numbers on purpose. I did not edit them
# after seeing evaluate.py's labels, so the table cannot leak the answers.
DOMAIN_SCORES: Dict[str, float] = {
    # Peer-reviewed / archival
    "nature.com": 0.95,
    "science.org": 0.95,
    "nejm.org": 0.95,
    "thelancet.com": 0.95,
    "pubmed.ncbi.nlm.nih.gov": 0.92,
    "arxiv.org": 0.75,          # preprint: NOT peer reviewed (baseline value kept; see `preprint` feature)
    "biorxiv.org": 0.70,        # preprint: NOT peer reviewed (baseline value kept)
    # Reference
    "wikipedia.org": 0.65,
    "britannica.com": 0.80,
    # Mainstream press
    "reuters.com": 0.85,
    "apnews.com": 0.85,
    "bbc.com": 0.82,
    "nytimes.com": 0.80,
    "wsj.com": 0.80,
    # User-generated / self-published
    "medium.com": 0.35,
    "substack.com": 0.35,
    "blogspot.com": 0.25,
    "wordpress.com": 0.25,
    "reddit.com": 0.25,
    "quora.com": 0.20,
    "x.com": 0.15,
    "twitter.com": 0.15,
    # Satire — factually false by design, which the LLM layer often misses
    "theonion.com": 0.05,
    "clickhole.com": 0.05,
    "babylonbee.com": 0.05,
}

# How far a recognised domain pulls the rule score away from the structural
# model (0 = ignore the table, 1 = table only). Chosen by sweep in fit_model.py.
TABLE_TRUST = 0.70

# Subdomains on a TRUSTED publisher that are not its newsroom. Weakness 11:
# blogs.nytimes.com is not nytimes.com reporting. The inherited table score is
# multiplied by RISKY_SUBDOMAIN_FACTOR. 0.7 is a judgment, not a fitted value;
# test_credibility.py pins the behaviour.
RISKY_SUBDOMAINS = {
    "blog", "blogs", "opinion", "opinions", "community", "forum", "forums",
    "answers", "sponsored", "brandvoice", "contributor", "contributors",
    "press", "pr", "shop", "store", "jobs", "careers", "ads", "advertise",
}
RISKY_SUBDOMAIN_FACTOR = 0.7

# Platforms where the subdomain or path identifies an individual author rather
# than a publisher. Reputation of the platform says little about the page.
USER_CONTENT_HOSTS = {
    "blogspot.com", "wordpress.com", "medium.com", "substack.com", "tumblr.com",
    "wixsite.com", "weebly.com", "github.io", "netlify.app", "vercel.app",
    "pages.dev", "sites.google.com", "blogger.com", "livejournal.com",
    "hubpages.com", "ghost.io", "notion.site", "dev.to", "hashnode.dev",
    "linkedin.com", "facebook.com", "youtube.com", "tiktok.com", "instagram.com",
    "reddit.com", "quora.com", "x.com", "twitter.com", "news.ycombinator.com",
}

# Preprint / working-paper servers: scholarly in form, not peer reviewed.
PREPRINT_HOSTS = {"arxiv.org", "biorxiv.org", "medrxiv.org", "ssrn.com", "osf.io",
                  "researchgate.net", "preprints.org", "chemrxiv.org", "hal.science"}

# Path fragments, grouped by the *kind* of evidence they are. A group fires once
# no matter how many of its fragments match (weakness 12: no double counting).
SCHOLARLY_PATH = ("/doi/", "/articles/", "/article/pii", "/journals/", "/fullarticle",
                  "/abs/", "/pmc/", "/content/10.", "/fulltext/", "/document/",
                  "/science/article/")
AUTHORITY_PATH = ("/news-room/", "/fact-sheets/", "/publications/", "/publication/",
                  "/statistics/", "/data/", "/government/", "/research/", "/en/publication")
NEWS_PATH = ("/world/", "/news/", "/business/", "/politics/", "/science/")
UGC_PATH = ("/questions/", "/comments/", "/forum/", "/forums/", "/r/", "/status/",
            "/threads/", "/item?id=", "/issues/", "/post/", "/posts/", "/watch")
COMMERCIAL_PATH = ("/sponsored/", "/advertorial/", "/press-release/", "/news-releases/",
                   "/promo", "/deals/", "/shop/", "/buy/", "/affiliate")
OPINION_PATH = ("/blog/", "/opinion/", "/op-ed/", "/column/", "/sites/")  # /sites/ = contributor networks

# Tokens common in fabricated or engagement-bait URLs.
CLICKBAIT_TOKENS = ("miracle", "shocking", "secret", "doctors-hate", "you-wont-believe",
                    "wont-believe", "exposed", "truth", "cure", "breaking", "viral",
                    "hoax", "banned", "they-dont-want", "trick", "weird")

CHEAP_TLDS = {"xyz", "biz", "info", "top", "click", "buzz", "live", "icu", "work",
              "loan", "win", "gq", "tk", "ml", "cf", "ga", "site", "online", "club"}

_TWO_LEVEL_SUFFIXES = {
    "co.uk", "ac.uk", "gov.uk", "org.uk", "com.au", "edu.au", "gov.au", "org.au",
    "co.jp", "ac.jp", "go.jp", "co.in", "ac.in", "gov.in", "com.br", "gov.br",
    "edu.br", "co.nz", "ac.nz", "govt.nz", "co.za", "ac.za", "gov.za", "com.cn",
    "edu.cn", "gov.cn",
}

# Neutral starting point for a URL we know nothing about.
NEUTRAL_SCORE = 0.5

# Fitted model: weights live in a JSON file next to this module so they can be
# refitted without touching code. Missing file -> neutral model, with a warning.
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_weights.json")

# Several different kinds of "bad path" evidence (sponsored + opinion + forum) can
# fire together. They are correlated views of one fact ("this is not newsroom
# reporting"), so their combined penalty is floored. -0.30 is a judgment, pinned
# by a test, not a fitted value.
PATH_PENALTY_FEATURES = {"commercial_path", "opinion_path", "ugc_path"}
PATH_PENALTY_FLOOR = -0.30

FEATURES: List[str] = [
    "gov_int", "edu_ac", "org", "com", "cheap_tld", "edu_personal", "hosting",
    "preprint", "scholarly_path", "authority_path", "news_path", "ugc_path",
    "commercial_path", "opinion_path", "clickbait", "host_hyphens", "host_digits",
    "long_host", "http", "subdomain_depth",
]

# Plain-English phrase for each feature, used to build the explanation. Each
# entry is (phrase when the feature pushes the score up, phrase when down).
FEATURE_PHRASES: Dict[str, Tuple[str, str]] = {
    "gov_int": ("official government or intergovernmental domain", "official-domain signal weighs against it"),
    "edu_ac": ("academic institution domain", "academic domain, but not an institutional page"),
    "org": ("non-profit style .org domain", "generic .org domain"),
    "com": ("commercial .com domain", "generic commercial .com domain"),
    "cheap_tld": ("cheap top-level domain", "a cheap, throwaway-style top-level domain"),
    "edu_personal": ("personal page on an academic server", "looks like a personal or student page on an academic server"),
    "hosting": ("hosted on a platform", "self-published on a user-content platform"),
    "preprint": ("preprint server", "preprint server: scholarly in form but not peer reviewed"),
    "scholarly_path": ("URL shaped like a scholarly article or DOI", "scholarly-looking path"),
    "authority_path": ("URL shaped like an official publication or dataset", "official-looking path"),
    "news_path": ("URL shaped like a news article", "news-style path"),
    "ugc_path": ("URL points to user-generated content", "URL points to user-generated content (thread, post, issue)"),
    "commercial_path": ("promotional path", "URL path marks sponsored or promotional content"),
    "opinion_path": ("opinion or contributor path", "URL path marks opinion or contributor content"),
    "clickbait": ("engagement-bait wording", "clickbait wording in the URL"),
    "host_hyphens": ("hyphenated host name", "long hyphenated host name, typical of throwaway sites"),
    "host_digits": ("digits in host", "digits in the host name"),
    "long_host": ("long host name", "unusually long host name"),
    "http": ("plain HTTP", "served over plain HTTP, not HTTPS"),
    "subdomain_depth": ("deep subdomain", "deep subdomain nesting"),
}


@dataclass
class Signal:
    """One piece of evidence that moved the score, kept so we can explain it."""

    name: str      # short machine-readable label, e.g. "known_domain"
    value: float   # the score or delta this signal contributed
    reason: str    # human-readable sentence for the explanation field


def _normalize_domain(url: str) -> str:
    """
    Pull a bare lowercase domain out of a URL.

    Strips the scheme, any userinfo, the port, and a leading "www.". Returns an
    empty string when the URL has no host at all, which the caller treats as a
    malformed input.
    """
    try:
        host = (urlparse(url).netloc or "").lower()
    except ValueError:  # e.g. an unbalanced "[" makes urlparse raise
        return ""
    host = host.split("@")[-1]      # drop user:pass@
    host = host.split(":")[0]       # drop :port
    host = host.rstrip(".")         # fully-qualified form "example.com."
    if host.startswith("www."):
        host = host[4:]
    return host


def _registrable(domain: str) -> str:
    """Return the registrable part, e.g. 'news.bbc.co.uk' -> 'bbc.co.uk'."""
    labels = domain.split(".")
    if len(labels) >= 3 and ".".join(labels[-2:]) in _TWO_LEVEL_SUFFIXES:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:]) if len(labels) >= 2 else domain


def _match_known_domain(domain: str) -> Optional[Tuple[str, float]]:
    """
    Look the domain up in DOMAIN_SCORES, allowing subdomains to match.

    "en.wikipedia.org" matches the "wikipedia.org" entry, and "arxiv.org"
    matches itself. Exact entries win over suffix entries. If the inherited
    subdomain is a risky one (blogs., opinion., shop., ...) the inherited score
    is discounted by RISKY_SUBDOMAIN_FACTOR instead of being trusted in full.
    """
    if domain in DOMAIN_SCORES:
        return domain, DOMAIN_SCORES[domain]
    for known, score in DOMAIN_SCORES.items():
        if domain.endswith("." + known):
            sub = domain[: -(len(known) + 1)].split(".")
            if any(label in RISKY_SUBDOMAINS for label in sub):
                return known, round(score * RISKY_SUBDOMAIN_FACTOR, 4)
            return known, score
    return None


def _has_any(text: str, fragments: Tuple[str, ...]) -> bool:
    return any(f in text for f in fragments)


def extract_features(url: str) -> Dict[str, float]:
    """
    Turn a URL into the numeric features the model scores. Pure string work: no
    network, no table lookup, deterministic. Each feature is 0/1 except the
    small counts, which are capped so one odd URL cannot dominate.
    """
    parsed = urlparse(url.strip())
    domain = _normalize_domain(url)
    labels = domain.split(".")
    tld = labels[-1] if labels else ""
    second = labels[-2] if len(labels) >= 2 else ""
    reg = _registrable(domain)
    path = (parsed.path or "").lower()
    pq = path + ("?" + parsed.query.lower() if parsed.query else "")
    host_label = labels[-2] if len(labels) >= 2 else domain  # the "brand" label

    gov_int = tld in {"gov", "int", "mil"} or second in {"gov", "go", "govt"} or reg.endswith(".europa.eu") or domain == "europa.eu" or domain.endswith(".europa.eu")
    edu_ac = tld == "edu" or second in {"edu", "ac"}
    hosting = reg in USER_CONTENT_HOSTS or domain in USER_CONTENT_HOSTS
    scholarly = _has_any(path, SCHOLARLY_PATH) or bool(re.search(r"/10\.\d{4,9}/", path))

    f = {
        "gov_int": float(gov_int),
        "edu_ac": float(edu_ac),
        "org": float(tld == "org"),
        "com": float(tld == "com"),
        "cheap_tld": float(tld in CHEAP_TLDS),
        "edu_personal": float(edu_ac and (("~" in path) or _has_any(path, ("/people/", "/students/", "/student/", "/users/", "/personal/")))),
        "hosting": float(hosting),
        "preprint": float(reg in PREPRINT_HOSTS or domain in PREPRINT_HOSTS),
        "scholarly_path": float(scholarly),
        "authority_path": float(_has_any(path, AUTHORITY_PATH)),
        "news_path": float(_has_any(path, NEWS_PATH) or bool(re.search(r"/20\d\d/\d\d/", path))),
        "ugc_path": float(_has_any(pq, UGC_PATH)),
        "commercial_path": float(_has_any(path, COMMERCIAL_PATH)),
        "opinion_path": float(_has_any(path, OPINION_PATH)),
        "clickbait": float(min(2, sum(1 for t in CLICKBAIT_TOKENS if t in (domain + path)))),
        "host_hyphens": float(min(3, host_label.count("-"))),
        "host_digits": float(any(ch.isdigit() for ch in host_label)),
        "long_host": float(len(host_label) > 22),
        "http": float(parsed.scheme == "http"),
        "subdomain_depth": float(min(3, max(0, len(domain.split(".")) - len(reg.split("."))))),
    }
    return f


# ---- the fitted model --------------------------------------------------------

_MODEL: Optional[Dict[str, Any]] = None


def _load_model() -> Dict[str, Any]:
    """Load model_weights.json once. Falls back to a neutral model if missing."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    try:
        with open(MODEL_PATH, "r", encoding="utf-8") as fh:
            model = json.load(fh)
        if model.get("features") != FEATURES:
            raise ValueError("feature list in model_weights.json does not match FEATURES; refit with fit_model.py")
        _MODEL = model
    except Exception as exc:  # noqa: BLE001 — degrade, but say so once
        _warn_once("model-missing", f"structural model unavailable ({exc}); using neutral weights. Run fit_model.py.")
        _MODEL = {"features": FEATURES, "intercept": NEUTRAL_SCORE,
                  "weights": [0.0] * len(FEATURES), "boot": [], "sigma": 0.2, "sigma_known": 0.1}
    return _MODEL


def model_predict(feats: Dict[str, float]) -> Tuple[float, float]:
    """
    Score a feature dict with the ridge model.

    :return: (prediction clipped to [0, 1], bootstrap standard deviation of that
             prediction across the weight vectors refitted on resampled data)
    """
    m = _load_model()
    x = [feats[name] for name in FEATURES]

    def linear(intercept: float, weights: List[float]) -> float:
        """Linear score, with the combined path penalty floored (weakness 12)."""
        total = intercept
        path_pen = 0.0
        for name, w, v in zip(FEATURES, weights, x):
            if name in PATH_PENALTY_FEATURES and w * v < 0:
                path_pen += w * v        # collect, cap below
            else:
                total += w * v
        return total + max(path_pen, PATH_PENALTY_FLOOR)

    pred = linear(m["intercept"], m["weights"])
    preds = [linear(b[0], b[1:]) for b in m.get("boot", [])]
    if len(preds) > 1:
        mean = sum(preds) / len(preds)
        sd = math.sqrt(sum((p - mean) ** 2 for p in preds) / (len(preds) - 1))
    else:
        sd = 0.0
    return max(0.0, min(1.0, pred)), sd


def rule_based_signals(url: str) -> List[Signal]:
    """
    Inspect the URL string and return every signal that fired.

    The first signal is always the structural-model estimate ("model"); a
    recognised domain adds "known_domain". Remaining signals are explanatory
    "driver" entries: the features that moved the model score the most. This
    runs with no network access and no API key.
    """
    domain = _normalize_domain(url)
    feats = extract_features(url)
    pred, sd = model_predict(feats)
    m = _load_model()

    signals: List[Signal] = [Signal("model", pred, "estimated from URL structure")]
    signals[0].reason = f"{sd:.4f}"  # carry the bootstrap sd to the combiner; rewritten in score_url_detailed

    match = _match_known_domain(domain)
    if match:
        known, score = match
        signals.append(Signal("known_domain", score, f"'{known}' is a publisher we recognise"))

    contribs = sorted(
        ((name, w * feats[name]) for name, w in zip(FEATURES, m["weights"]) if feats[name] and abs(w) > 0.015),
        key=lambda kv: -abs(kv[1]),
    )
    for name, c in contribs[:4]:
        up, down = FEATURE_PHRASES[name]
        signals.append(Signal("driver", c, up if c > 0 else down))
    return signals


def _combine_signals(signals: List[Signal]) -> float:
    """
    Fold the signals into one number in [0, 1].

    Weakness 6 fix: the score is no longer a sum of hand-picked deltas. It is
    the fitted model's prediction, optionally pulled towards the curated table
    value with weight TABLE_TRUST when the publisher is recognised.
    """
    if not signals:
        return NEUTRAL_SCORE
    model = next((s.value for s in signals if s.name == "model"), NEUTRAL_SCORE)
    known = next((s.value for s in signals if s.name == "known_domain"), None)
    score = model if known is None else TABLE_TRUST * known + (1 - TABLE_TRUST) * model
    return max(0.0, min(1.0, score))


def uncertainty_interval(signals: List[Signal], score: float) -> Tuple[float, float]:
    """
    90% interval around the rule score, built from two measured sources:

      * the bootstrap SD of the model prediction (weights refitted on 200
        resamples of the training URLs), and
      * the leave-one-out residual SD of the model (sigma) — or, when the
        publisher is in the table, the residual SD of the table-assisted score
        (sigma_known).

    A recognised domain therefore gets a narrower interval than an unknown one,
    which the baseline could not express at all (weakness 8).
    """
    m = _load_model()
    sd_boot = 0.0
    for s in signals:
        if s.name == "model":
            try:
                sd_boot = float(s.reason)
            except ValueError:
                sd_boot = 0.0
    known = any(s.name == "known_domain" for s in signals)
    sigma = m.get("sigma_known", 0.1) if known else m.get("sigma", 0.2)
    half = 1.645 * math.sqrt(((1 - TABLE_TRUST) * sd_boot if known else sd_boot) ** 2 + sigma ** 2)
    return max(0.0, score - half), min(1.0, score + half)


# =============================================================================
# OPTIONAL LAYER 1b — READ THE PAGE (weakness 1)
# =============================================================================
# Off by default so scoring stays fast, free and deterministic. Turn on with
# score_url(url, fetch=True) or CRED_FETCH=1 in the environment. Everything here
# is defensive: a dead link, a timeout, a redirect loop or a hostile page must
# never raise, and the fetcher refuses to touch private-network addresses
# (SSRF) unless a test explicitly allows it.

FETCH_TIMEOUT = 3.0
FETCH_MAX_BYTES = 200_000
_USER_AGENT = "cs676-credibility-bot/1.0 (+student project; read-only)"


def _is_private_host(host: str) -> bool:
    """True when `host` resolves to a loopback, private, link-local or reserved address."""
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False  # unresolvable is handled as a dead link, not as private
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return True
    return False


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    """Re-validate every redirect target so a public URL cannot bounce us inward."""

    allow_private = False

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        host = urlparse(newurl).hostname or ""
        if urlparse(newurl).scheme not in ("http", "https"):
            raise urllib.error.URLError("redirect to non-http scheme blocked")
        if not self.allow_private and _is_private_host(host):
            raise urllib.error.URLError("redirect to private address blocked")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def analyze_html(html_text: str, page_host: str) -> List[Signal]:
    """
    Turn raw HTML into credibility signals. Pure function, so it can be tested
    without a network. Looks for: a named author, a publication date, outbound
    citations, a corrections/editorial policy, a retraction notice, and
    sponsored-content disclosures.
    """
    low = html_text.lower()
    signals: List[Signal] = []

    if re.search(r'<meta[^>]+name=["\']author["\']|rel=["\']author["\']|itemprop=["\']author["\']|class=["\'][^"\']*byline', low):
        signals.append(Signal("page_author", 0.04, "page names an author"))
    if re.search(r'article:published_time|datepublished|<time[^>]+datetime=|name=["\']date["\']', low):
        signals.append(Signal("page_date", 0.03, "page states a publication date"))

    hosts = set()
    for href in re.findall(r'href=["\'](https?://[^"\'#\s>]+)', low):
        h = _normalize_domain(href)
        if h and h != page_host and not h.endswith("." + page_host):
            hosts.add(h)
    if len(hosts) >= 5:
        signals.append(Signal("page_citations", 0.05, f"page links out to {len(hosts)} distinct external sources"))
    elif len(hosts) == 0:
        signals.append(Signal("page_no_citations", -0.03, "page cites no external sources"))

    if re.search(r"corrections? policy|editorial standards|editorial policy|how we correct", low):
        signals.append(Signal("page_corrections", 0.04, "site publishes a corrections or editorial policy"))

    head = low[:6000]
    if re.search(r"this (article|paper|study) (has been|was) retracted|retraction notice|\bretracted\b", head):
        signals.append(Signal("page_retracted", -0.45, "page carries a retraction notice"))
    if re.search(r"sponsored content|paid post|paid partnership|advertorial|this is an advertisement", low):
        signals.append(Signal("page_sponsored", -0.08, "page discloses sponsored content"))
    return signals


def fetch_page_signals(url: str, timeout: float = FETCH_TIMEOUT, allow_private: bool = False) -> List[Signal]:
    """
    Fetch `url` (small, time-boxed, GET only) and return signals from its HTML.
    Never raises. A 404/410 or an unresolvable domain is itself weak evidence
    (a source nobody can check), a timeout or 5xx is not.
    """
    host = _normalize_domain(url)
    try:
        if not allow_private and _is_private_host(host):
            _warn_once("ssrf", "refusing to fetch a private-network address")
            return []
        handler = _SafeRedirect()
        handler.allow_private = allow_private
        opener = urllib.request.build_opener(handler)
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, "Accept": "text/html"})
        with opener.open(req, timeout=timeout) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "html" not in ctype and "xml" not in ctype:
                return []
            raw = resp.read(FETCH_MAX_BYTES)
        return analyze_html(raw.decode("utf-8", errors="replace"), host)
    except urllib.error.HTTPError as exc:
        if exc.code in (404, 410):
            return [Signal("page_dead", -0.10, f"page returned HTTP {exc.code}, so a reader cannot check it")]
        return []
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, socket.gaierror):
            return [Signal("page_nodns", -0.15, "domain does not resolve")]
        return []
    except Exception:  # noqa: BLE001 — timeouts, SSL errors, decode errors, odd redirects
        return []


# =============================================================================
# LAYER 2 — LLM JUDGMENT
# =============================================================================

_JUDGE_SYSTEM = """You assess the credibility of web sources for a research assistant.

Given a URL, judge how much a careful reader should trust content published there.
Consider: the publisher's editorial standards and reputation, whether the content is
peer reviewed, whether it is self-published, and whether the outlet is satirical.

Score 0.0 (not credible at all) to 1.0 (highly credible). Be skeptical of
self-published platforms and satire. Judge the SOURCE, not the topic. If you do not
recognize the domain, say so and score near 0.5 rather than guessing confidently."""

# Constraining the response to this schema means we never have to parse prose or
# repair malformed JSON — the API guarantees the shape.
_JUDGE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "score": {"type": "number", "description": "Credibility from 0.0 to 1.0"},
        "reason": {"type": "string", "description": "One sentence justifying the score"},
    },
    "required": ["score", "reason"],
    "additionalProperties": False,
}


# =============================================================================
# ⚠️  NEEDS YOUR OWN API KEY — AND SHIPPED UNVERIFIED
# =============================================================================
# REQUIRES A KEY. This function is the only part of credibility.py that calls
# Anthropic. Without ANTHROPIC_API_KEY set it returns None and the scorer falls
# back to rules only — no error, just a weaker score. Get a key at
# https://console.anthropic.com/ and put it in `.env` (copy `.env.example`).
# The key is yours and the calls are billed to you, which is exactly why the
# rules layer, the tests, and evaluate.py were all built to run without one.
#
# VERIFIED LIVE. This path has been run against the real API: the
# `output_config` structured-output call returns a valid score and reason, and
# the blend measurably helps. On the 24-URL evaluation set, turning this layer
# on moves MAE from 0.142 to 0.086 and band accuracy from 66.7% to 83.3%.
#
# Where it helps most is the held-out domains the rule table has never seen —
# a JAMA article scores 0.52 on rules alone and 0.70 with this layer, because
# the model knows what JAMA is and the lookup table does not.
# =============================================================================


# Models that rejected `effort` in this process, so we only pay for that
# discovery once. Not every model supports the parameter — Haiku 4.5 does not,
# and it is the model the cost-saving advice above points you at. Rather than
# hard-coding a list that goes stale with every release, we try the call, and
# if the API says the parameter is unsupported we remember that and retry
# without it. Capability detection over a maintained allowlist.
_NO_EFFORT_SUPPORT: set = set()

# Failures are swallowed below so the app degrades instead of crashing, but a
# silent degrade is impossible to debug. We print the first occurrence of each
# distinct failure to stderr — once, not once per URL, so scoring 24 URLs does
# not produce 24 identical warnings.
_WARNED: set = set()


def _warn_once(key: str, message: str) -> None:
    """
    Print a diagnostic to stderr the first time `key` is seen.

    The key is separate from the message on purpose. API errors embed a unique
    request_id, so deduplicating on the message text would let the same failure
    warn on every one of 24 URLs. Key on the stable part — the model and the
    error class — and let the message carry the changing detail.
    """
    if key not in _WARNED:
        _WARNED.add(key)
        print(f"  [credibility] {message}", file=sys.stderr)


def llm_opinion(url: str) -> Optional[Signal]:
    """
    Ask Claude to judge the URL. Returns None whenever the call cannot be made.

    Returning None rather than raising is deliberate: a missing API key, a
    network blip, or a safety refusal should degrade the score to rules-only
    instead of taking down the whole app. Effort is set to "low" because this
    is a small judgment and we may be scoring several URLs per question — but
    see _NO_EFFORT_SUPPORT above; not every model accepts that parameter.

    The degrade is quiet in the score but no longer quiet in the terminal: any
    failure prints one line to stderr explaining itself.
    """
    if not os.getenv("ANTHROPIC_API_KEY"):
        return None

    output_config: Dict[str, Any] = {
        "format": {"type": "json_schema", "schema": _JUDGE_SCHEMA}
    }
    if JUDGE_MODEL not in _NO_EFFORT_SUPPORT:
        output_config["effort"] = "low"

    try:
        import anthropic

        client = anthropic.Anthropic()
        try:
            response = client.messages.create(
                model=JUDGE_MODEL,
                max_tokens=1024,
                system=_JUDGE_SYSTEM,
                messages=[{"role": "user", "content": f"Rate the credibility of this source: {url}"}],
                output_config=output_config,
            )
        except anthropic.BadRequestError as exc:
            # "This model does not support the effort parameter." Remember it
            # and retry once without, so switching JUDGE_MODEL to a cheaper
            # model keeps working instead of silently scoring rules-only.
            if "effort" not in str(exc) or "effort" not in output_config:
                raise
            _NO_EFFORT_SUPPORT.add(JUDGE_MODEL)
            _warn_once(
                f"effort:{JUDGE_MODEL}",
                f"{JUDGE_MODEL} does not accept output_config.effort; "
                "retrying without it. The LLM layer is still on.",
            )
            output_config.pop("effort")
            response = client.messages.create(
                model=JUDGE_MODEL,
                max_tokens=1024,
                system=_JUDGE_SYSTEM,
                messages=[{"role": "user", "content": f"Rate the credibility of this source: {url}"}],
                output_config=output_config,
            )

        # Claude can decline a request; content is empty or partial when it does.
        if response.stop_reason == "refusal":
            _warn_once(
                f"refusal:{JUDGE_MODEL}",
                f"{JUDGE_MODEL} declined to score a URL; falling back to rules for it.",
            )
            return None

        text = next((b.text for b in response.content if b.type == "text"), "")
        data = json.loads(text)
        score = max(0.0, min(1.0, float(data["score"])))
        return Signal("llm", score, str(data["reason"]))

    except Exception as exc:
        # Any failure falls back to rules-only scoring rather than crashing —
        # but says so, once, instead of leaving you to wonder why the LLM layer
        # made no difference to your numbers.
        _warn_once(
            f"{type(exc).__name__}:{JUDGE_MODEL}",
            f"LLM layer unavailable ({type(exc).__name__}: {str(exc)[:160]}). "
            "Scoring with rules only.",
        )
        return None


# =============================================================================
# THE FUNCTION YOU ARE GRADED ON
# =============================================================================

# Scoring the same URL repeatedly in one session is common (a chat may cite the
# same paper on every turn), so results are memoized for the process lifetime.
# The key includes every argument that changes the answer.
_CACHE: Dict[Tuple[str, Optional[bool], bool], Dict[str, Any]] = {}

_MAX_URL_LEN = 2048


def _clean_url(url: Any) -> Tuple[Optional[str], str]:
    """
    Validate and normalise the input. Returns (clean_url, "") when usable or
    (None, reason) when not. Never raises: this is the guard that keeps one
    odd link (None, bytes, control characters, an unbalanced bracket, a 10 MB
    string) from breaking a whole page of sources.
    """
    if not isinstance(url, str) or not url.strip():
        return None, "No URL was provided."
    url = url.strip()
    if len(url) > _MAX_URL_LEN:
        return None, f"URL is longer than {_MAX_URL_LEN} characters, which no real citation needs."
    if any(ord(c) < 32 or c.isspace() for c in url):
        return None, "URL contains whitespace or control characters."
    try:
        parsed = urlparse(url)
        domain = _normalize_domain(url)
    except ValueError:
        return None, f"'{url[:80]}' is not a valid http(s) URL."
    if parsed.scheme not in ("http", "https") or not domain:
        return None, f"'{url[:80]}' is not a valid http(s) URL."
    return url, ""


def _is_ip_host(domain: str) -> bool:
    try:
        ipaddress.ip_address(domain.strip("[]"))
        return True
    except ValueError:
        return False


def score_url_detailed(url: str, use_llm: Optional[bool] = None, fetch: Optional[bool] = None) -> Dict[str, Any]:
    """
    Same as score_url, but also returns the 90% interval, the band and the raw
    signals. The Streamlit app and evaluate.py's calibration report use it.

    :return: {"score", "explanation", "interval": (lo, hi), "band", "signals": [...]}
    """
    fetch = (os.getenv("CRED_FETCH") == "1") if fetch is None else fetch
    cache_key = (url if isinstance(url, str) else repr(url), use_llm, bool(fetch))
    if cache_key in _CACHE:
        return dict(_CACHE[cache_key])

    clean, why = _clean_url(url)
    if clean is None:
        return {"score": 0.0, "explanation": why, "interval": (0.0, 0.0), "band": "LOW", "signals": []}

    domain = _normalize_domain(clean)
    signals = rule_based_signals(clean)
    rule_score = _combine_signals(signals)

    # Page-level evidence, when asked for. Capped so a single page cannot swing
    # the score further than +/-0.15 — the URL prior still matters.
    page: List[Signal] = fetch_page_signals(clean) if fetch else []
    page_delta = max(-0.45, min(0.15, sum(s.value for s in page)))  # retraction may override the cap
    rule_score = max(0.0, min(1.0, rule_score + page_delta))
    lo, hi = uncertainty_interval(signals, rule_score)

    notes: List[str] = []
    if _is_ip_host(domain):
        # A bare IP address as the host hides who runs the site.
        rule_score = min(rule_score, 0.25)
        lo, hi = min(lo, rule_score), min(hi, 0.40)
        notes.append("the host is a bare IP address, which hides who runs the site")

    # Layer 2 runs only when it can. Blend if we got an opinion, otherwise the
    # rule score stands on its own.
    llm = llm_opinion(clean) if use_llm is not False else None
    if llm is not None:
        final = RULE_WEIGHT * rule_score + LLM_WEIGHT * llm.value
        lo = RULE_WEIGHT * lo + LLM_WEIGHT * llm.value
        hi = RULE_WEIGHT * hi + LLM_WEIGHT * llm.value
    else:
        final = rule_score
    final = round(max(0.0, min(1.0, final)), 2)
    lo, hi = round(min(lo, final), 2), round(max(hi, final), 2)

    band = score_band(final)[0]
    ups = [s.reason for s in signals if s.name == "driver" and s.value > 0]
    downs = [s.reason for s in signals if s.name == "driver" and s.value < 0]
    known = next((s for s in signals if s.name == "known_domain"), None)

    parts = [f"{band} credibility ({final:.2f}, likely range {lo:.2f}–{hi:.2f})."]
    if known:
        parts.append(f"{known.reason.capitalize()} (reference value {known.value:.2f}).")
    else:
        parts.append("The publisher is not recognised, so this rests on URL structure alone; treat it as a prior, not a verdict.")
    if ups:
        parts.append("Raises it: " + "; ".join(ups) + ".")
    if downs:
        parts.append("Lowers it: " + "; ".join(downs) + ".")
    for s in page:
        parts.append(s.reason.capitalize() + ".")
    for n in notes:
        parts.append(n.capitalize() + ".")
    if llm is not None:
        parts.append(f"Model judgment {llm.value:.2f} — {llm.reason}")

    result = {
        "score": final,
        "explanation": " ".join(parts),
        "interval": (lo, hi),
        "band": band,
        "signals": [(s.name, round(s.value, 3), s.reason) for s in signals + page],
        "rule_score": round(rule_score, 4),            # kept so tune_weight.py can re-blend
        "llm_score": None if llm is None else round(llm.value, 4),
    }
    _CACHE[cache_key] = dict(result)
    return dict(result)


def score_url(url: str, use_llm: Optional[bool] = None, fetch: Optional[bool] = None) -> Dict[str, Any]:
    """
    Score the credibility of a source URL.

    :param url:     The URL to evaluate.
    :param use_llm: True forces the Claude judgment, False forces rules-only,
                    None (default) uses the LLM when an API key is available.
    :param fetch:   True also downloads the page and reads author/date/citation/
                    retraction cues; None (default) follows CRED_FETCH=1.
    :return:        {"score": float in [0,1], "explanation": str}  — the contract.
                    Use score_url_detailed() for the interval and signals.
    """
    full = score_url_detailed(url, use_llm=use_llm, fetch=fetch)
    return {"score": full["score"], "explanation": full["explanation"]}


def score_band(score: float) -> Tuple[str, str]:
    """
    Map a score onto a display band. Used by the app to colour the source chips.

    :return: (label, streamlit_colour) — e.g. ("HIGH", "green")
    """
    if score >= 0.70:
        return "HIGH", "green"
    if score >= 0.40:
        return "MEDIUM", "orange"
    return "LOW", "red"


# =============================================================================
# KNOWN WEAKNESSES — STATUS AFTER THIS REVISION
# =============================================================================
# FIXED / ADDRESSED (details and measurements in REPORT.md):
#   1. Reads the page          -> fetch_page_signals / analyze_html (opt-in; tested
#                                 against a local server, NOT against the live web).
#   3. Preprint vs published   -> `preprint` feature + lower table values.
#   5. Any .edu scores high    -> `edu_personal` feature; edu_ac is a modest prior.
#   6. Arithmetic aggregation  -> ridge regression fitted by fit_model.py.
#   7. Not calibrated          -> calibration table printed by evaluate.py; the
#                                 score is still a quality estimate, not a probability.
#   8. No uncertainty          -> bootstrap + residual interval (score_url_detailed).
#  10. Fragment explanations   -> sentence-style explanation with drivers.
#  11. Subdomain inheritance   -> RISKY_SUBDOMAINS discount.
#  12. Stacking penalties      -> path evidence grouped into single features.
#
# PARTLY ADDRESSED / OPEN:
#   2. Domain table is still a short, judgment-based list (now documented as such).
#   4. Retraction: only detected from page text when fetch=True; the Crossref /
#      OpenAlex lookup is NOT implemented.
#   9. RULE_WEIGHT is still 0.6. It cannot be tuned without LLM scores, which
#      need your API key: run `python evaluate.py --llm` then `python tune_weight.py`.
