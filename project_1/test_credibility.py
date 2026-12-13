"""
test_credibility.py — contract tests for score_url().

    python test_credibility.py

These check the SHAPE of your output, not its quality. They must keep passing
however much you rewrite the internals — the app, the grader, and evaluate.py
all rely on this contract. Use `evaluate.py` to measure quality.

Deliverable 1 asks for "initial testing to validate input/output handling".
This file is that, and adding your own cases here is part of the deliverable.

No pytest required, deliberately — one less thing to install.
"""

from credibility import score_band, score_url

PASSED = 0
FAILED = 0


def check(condition: bool, description: str) -> None:
    """Assert-with-a-label so one failure doesn't stop the whole run."""
    global PASSED, FAILED
    if condition:
        PASSED += 1
        print(f"  PASS  {description}")
    else:
        FAILED += 1
        print(f"  FAIL  {description}")


print("\nContract: return shape")
result = score_url("https://www.nature.com/articles/example", use_llm=False)
check(isinstance(result, dict), "returns a dict")
check(set(result.keys()) == {"score", "explanation"}, "has exactly the keys 'score' and 'explanation'")
check(isinstance(result["score"], float), "score is a float")
check(isinstance(result["explanation"], str), "explanation is a str")
check(len(result["explanation"]) > 0, "explanation is not empty")

print("\nContract: score range")
for url in [
    "https://www.nature.com/x",
    "https://medium.com/@a/b",
    "http://unknown-site.xyz/page",
    "https://en.wikipedia.org/wiki/X",
]:
    score = score_url(url, use_llm=False)["score"]
    check(0.0 <= score <= 1.0, f"{url[:40]:<42} -> {score:.2f} is within [0, 1]")

print("\nContract: malformed input is handled, not raised")
for bad in ["", "   ", "not a url", "ftp://files.example.com/x", "javascript:alert(1)", "//example.com"]:
    try:
        bad_result = score_url(bad, use_llm=False)
        ok = isinstance(bad_result, dict) and 0.0 <= bad_result["score"] <= 1.0
        check(ok, f"{bad!r:<28} -> {bad_result['score']:.2f} (no exception)")
    except Exception as e:
        check(False, f"{bad!r:<28} raised {type(e).__name__}")

print("\nContract: determinism")
a = score_url("https://arxiv.org/abs/1706.03762", use_llm=False)
b = score_url("https://arxiv.org/abs/1706.03762", use_llm=False)
check(a == b, "same URL scored twice gives the same result")

print("\nSanity: ordering the baseline should already get right")
journal = score_url("https://www.nature.com/articles/x", use_llm=False)["score"]
blog = score_url("https://randomblog.blogspot.com/x", use_llm=False)["score"]
check(journal > blog, f"a journal ({journal:.2f}) outranks a personal blog ({blog:.2f})")

gov = score_url("https://www.census.gov/data", use_llm=False)["score"]
throwaway = score_url("http://whatever.xyz/page", use_llm=False)["score"]
check(gov > throwaway, f"a .gov source ({gov:.2f}) outranks a throwaway domain ({throwaway:.2f})")

print("\nContract: score_band")
check(score_band(0.9)[0] == "HIGH", "0.90 -> HIGH")
check(score_band(0.5)[0] == "MEDIUM", "0.50 -> MEDIUM")
check(score_band(0.1)[0] == "LOW", "0.10 -> LOW")


# =============================================================================
# My own tests (Project 1, Part 1: "your own added test cases")
# =============================================================================
import http.server
import threading

import credibility as C
from credibility import analyze_html, extract_features, fetch_page_signals, score_url_detailed

print("\nOwn: hostile and odd input never raises")
for odd in [None, 123, b"https://a.com", [], "http://[::1", "https://" + "a" * 5000 + ".com",
            "https://exa mple.com", "http://\x00bad.com", "https://example.com/\n", "HTTPS://WWW.NATURE.COM/x"]:
    try:
        r = score_url(odd, use_llm=False)
        check(isinstance(r["score"], float) and 0.0 <= r["score"] <= 1.0 and isinstance(r["explanation"], str),
              f"{str(odd)[:30]!r:<34} -> contract holds ({r['score']:.2f})")
    except Exception as e:  # noqa: BLE001
        check(False, f"{str(odd)[:30]!r:<34} raised {type(e).__name__}")
check(score_url("HTTPS://WWW.NATURE.COM/x", use_llm=False)["score"] > 0.8, "upper-case scheme/host still recognised as nature.com")

print("\nOwn: weakness 11 — risky subdomains do not inherit full trust")
news = score_url("https://www.nytimes.com/2024/01/01/world/x.html", use_llm=False)["score"]
blogs = score_url("https://blogs.nytimes.com/2024/01/01/x.html", use_llm=False)["score"]
check(blogs < news - 0.05, f"blogs.nytimes.com ({blogs:.2f}) scores below nytimes.com ({news:.2f})")
wiki = score_url("https://en.wikipedia.org/wiki/X", use_llm=False)["score"]
check(abs(wiki - score_url("https://www.wikipedia.org/wiki/X", use_llm=False)["score"]) < 0.05, "en.wikipedia.org still inherits wikipedia.org")

print("\nOwn: weakness 5 — personal pages on .edu are not institutional")
inst = score_url("https://www.mit.edu/research/example", use_llm=False)["score"]
personal = score_url("https://cs.stanford.edu/~jdoe/notes.html", use_llm=False)["score"]
check(personal < inst - 0.2, f"~user page ({personal:.2f}) well below institutional page ({inst:.2f})")

print("\nOwn: weakness 12 — repeated path hints do not stack")
one = score_url("https://example.com/sponsored/x", use_llm=False)["score"]
many = score_url("https://example.com/sponsored/blog/forum/comments/x", use_llm=False)["score"]
check(many >= one - 0.25, f"stacking is bounded: 1 hint {one:.2f}, 4 hints {many:.2f}")
check(extract_features("https://example.com/sponsored/promo/deals/")["commercial_path"] == 1.0, "a feature group fires once, as a 0/1")

print("\nOwn: preprints rank below peer-reviewed venues, hosting below publishers")
check(score_url("https://arxiv.org/abs/1", use_llm=False)["score"] < score_url("https://www.nature.com/articles/x", use_llm=False)["score"], "arxiv < nature")
check(score_url("https://someone.github.io/post", use_llm=False)["score"] < score_url("https://www.bbc.com/news/x", use_llm=False)["score"], "github.io < bbc")
check(score_url("http://miracle-cure-news.biz/doctors-hate-this", use_llm=False)["score"] < 0.15, "clickbait + cheap TLD + http scores below 0.15")

print("\nOwn: uncertainty interval")
d_known = score_url_detailed("https://www.reuters.com/world/x/", use_llm=False, fetch=False)
d_unknown = score_url_detailed("https://some-unseen-publisher.com/story", use_llm=False, fetch=False)
check(d_known["interval"][0] <= d_known["score"] <= d_known["interval"][1], "score lies inside its own interval")
w_known = d_known["interval"][1] - d_known["interval"][0]
w_unknown = d_unknown["interval"][1] - d_unknown["interval"][0]
check(w_known < w_unknown, f"recognised publisher has a narrower interval ({w_known:.2f}) than an unknown one ({w_unknown:.2f})")
check("not recognised" in d_unknown["explanation"], "explanation says when the publisher is unknown")
check(score_url_detailed("http://192.168.0.1/page", use_llm=False, fetch=False)["score"] <= 0.25, "bare IP host is capped at 0.25")

print("\nOwn: explanation is a sentence, not a fragment list")
ex = score_url("https://www.nature.com/articles/s41586-021-03819-2", use_llm=False)["explanation"]
check(ex.startswith("HIGH credibility (") and "recognise" in ex, "explanation leads with band, score and range")

print("\nOwn: page analysis (pure function, no network)")
good = ('<html><head><meta name="author" content="A"><meta property="article:published_time" content="2024-01-01"></head>'
        '<body>Our corrections policy. ' + ''.join(f'<a href="https://src{i}.org/x">s</a>' for i in range(6)) + '</body></html>')
names = {s.name for s in analyze_html(good, "example.com")}
check({"page_author", "page_date", "page_citations", "page_corrections"} <= names, "author, date, citations and corrections policy detected")
check("page_retracted" in {s.name for s in analyze_html("<title>Retraction notice: X</title><body>This article has been retracted.</body>", "x.com")}, "retraction notice detected")
check(any(s.name == "page_retracted" and s.value < -0.3 for s in analyze_html("This article has been retracted.", "x.com")), "retraction is a large negative signal")

print("\nOwn: fetching against a LOCAL test server (no internet needed)")
PAGES = {"/good": (200, good), "/gone": (404, "nope"), "/retracted": (200, "<html><title>Retraction notice</title>This article has been retracted.</html>"),
         "/binary": (200, "x")}


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        code, body = PAGES.get(self.path, (404, ""))
        self.send_response(code)
        self.send_header("Content-Type", "application/pdf" if self.path == "/binary" else "text/html")
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *a):  # silence
        pass


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{server.server_address[1]}"
check(fetch_page_signals(base + "/good") == [], "private/loopback address is refused by default (SSRF guard)")
check({"page_author", "page_citations"} <= {s.name for s in fetch_page_signals(base + "/good", allow_private=True)}, "good page: author and citations read from live fetch")
check([s.name for s in fetch_page_signals(base + "/gone", allow_private=True)] == ["page_dead"], "HTTP 404 -> page_dead signal")
check("page_retracted" in {s.name for s in fetch_page_signals(base + "/retracted", allow_private=True)}, "retracted page flagged via fetch")
check(fetch_page_signals(base + "/binary", allow_private=True) == [], "non-HTML content type ignored")
check(fetch_page_signals("http://does-not-exist.invalid/x") == [] or fetch_page_signals("http://does-not-exist.invalid/x")[0].name == "page_nodns", "unresolvable domain handled without raising")
server.shutdown()

print("\nOwn: model file is consistent with the feature list")
check(C._load_model()["features"] == C.FEATURES, "model_weights.json matches FEATURES")
check(len(C._load_model()["boot"]) >= 100, "bootstrap weight vectors are present")

print(f"\n{'=' * 60}")
print(f"  {PASSED} passed, {FAILED} failed")
print(f"{'=' * 60}\n")
raise SystemExit(1 if FAILED else 0)
