# Project 1 Technique Report — Learning a Credibility Score from URL Structure

CS676, Project 1. Code: `credibility.py`, `fit_model.py`, `evaluate.py`, `labelled_extra.py`, `test_credibility.py`, `tune_weight.py`.

> **Read this first.** What was and was not verified is spelled out in Section 7. In short: everything in the *rules* layer was run and measured offline. The **LLM layer, live-web page fetching, and public deployment were not run** (they need a paid API key, open internet and a Hugging Face account). Labels are one person's judgment. Reference details in Section 3 should be checked against the originals before submission.

## 1. Summary

The baseline scored a URL by looking it up in a ~30-entry table and adding hand-picked deltas. It fails exactly where a lookup fails: on publishers it has never seen. I replaced the aggregation with a **ridge-regression model over 20 structural URL features**, fitted on 56 newly labelled URLs, with the old table kept as a *prior* that pulls the score towards a known value. I added a **bootstrap uncertainty interval**, an **opt-in page reader**, subdomain/stacking fixes, and a sentence-style explanation. The contract (`{"score": float, "explanation": str}`) is unchanged.

| Metric (24-URL `evaluate.py`, rules only) | Baseline | Now |
|---|---|---|
| Mean absolute error | 0.142 | **0.086** |
| Band accuracy (HIGH/MEDIUM/LOW) | 66.7% | **87.5%** |
| Worst single error | 0.410 | **0.260** |
| MAE on the 8 held-out domains | 0.243 | **0.090** |
| MAE on the 16 table domains | 0.092 | 0.084 |

The honest reading: **almost all of the gain is on held-out domains** (0.243 → 0.090). On domains the table already knew, there is little to gain (0.092 → 0.084). That is the pattern the project brief predicted, and it is what a "better algorithm, not a longer table" should look like.

## 2. Algorithm and rationale

**Pipeline** (`score_url_detailed`):

1. **Validate** (`_clean_url`): reject non-strings, empty/over-long (>2048) input, whitespace/control characters, unbalanced brackets and non-http(s) schemes with a 0.0 score and a reason — never an exception.
2. **Features** (`extract_features`): 20 deterministic features from the string: institutional TLD (`gov_int`, `edu_ac`), personal pages on academic servers (`edu_personal`), user-content hosting (`hosting`), preprint servers (`preprint`), path-shape groups (`scholarly_path`, `authority_path`, `news_path`, `ugc_path`, `commercial_path`, `opinion_path`), clickbait tokens, throwaway-style host names (hyphens, digits, length), cheap TLDs, plain HTTP, subdomain depth.
3. **Model** (`model_predict`): `score = b + Σ wᵢxᵢ`, clipped to [0,1]. Weights come from ridge regression (`fit_model.py`, α chosen by leave-one-out CV).
4. **Table as prior**: for a recognised publisher, `rule = 0.7·table + 0.3·model` (`TABLE_TRUST`). Subdomains such as `blogs.`, `opinion.`, `shop.` inherit only 70% of the parent's table value.
5. **Optional page reader** (`fetch_page_signals`, off unless `fetch=True` or `CRED_FETCH=1`): author, date, ≥5 distinct outbound citations, corrections policy, sponsored disclosure, retraction notice; dead link (404/410) and non-resolving domain count as weak negative evidence. Capped at +0.15 / −0.45 so one page cannot override everything.
6. **Optional LLM layer** (unchanged from the baseline): blended with `RULE_WEIGHT`.
7. **Interval + explanation**: 90% interval from the bootstrap of the model weights plus the leave-one-out residual SD; explanation states band, range, whether the publisher is recognised, and the features that raised or lowered the score.

**Why a model rather than more rules.** A table memorises; features generalise. "A `.gov` host whose path looks like a publication" is one rule that covers `cdc.gov`, `ons.gov.uk` and `imf.org`-style sites without listing them. Ridge regression was chosen because with ~56 labelled points and 20 correlated features an unpenalised fit would overfit, and because the coefficients are directly readable. I did *not* use lasso: with so few labels its selection would be unstable, and I would rather show all the coefficients.

**Learned weights** (positive raises the score; intercept +0.64):

| Feature | Weight | | Feature | Weight |
|---|---|---|---|---|
| `edu_personal` | −0.31 | | `org` | +0.14 |
| `hosting` | −0.25 | | `scholarly_path` | +0.13 |
| `gov_int` | +0.23 | | `commercial_path` | −0.12 |
| `preprint` | −0.22 | | `news_path` | +0.12 |
| `ugc_path` | −0.21 | | `host_hyphens` | −0.08 |
| `opinion_path` | −0.19 | | `authority_path` | +0.08 |
| `clickbait` | −0.15 | | `http`, `cheap_tld` | −0.06 each |

All signs match what I would have written by hand, which is reassuring but also means the model largely *formalises* common sense and then sets the magnitudes from data.

**Weaknesses addressed** (numbering from `credibility.py`): 1 (page reader), 3 (preprint feature), 5 (`edu_personal`), 6 (fitted aggregation), 7 (calibration table, below), 8 (interval), 10 (explanation), 11 (risky subdomains), 12 (grouped, floored path penalties; combined floor −0.30). Not done: 2 (table is still judgment-based), 4 (no Crossref/OpenAlex lookup), 9 (needs LLM scores).

## 3. Related work

* **How people judge credibility.** Fogg et al. (2003) found that, for large samples of web users, surface design and apparent professionalism dominated judgments; Metzger (2007) reviews checklist and dual-process models of web credibility. Both support using *surface cues*, but also warn that cues can be gamed, which is why I treat URL structure as a prior and add page-level evidence as an option.
* **Learning from URL strings.** Ma et al. (2009) classify malicious sites from lexical and host-based URL features — evidence that URL strings carry real signal. My features are lexical in the same spirit, but target credibility rather than maliciousness.
* **Source-level factuality.** Baly et al. (2018) predict the factuality of news *media sources* from article text, Wikipedia, Twitter and URL/domain features, showing that source reputation is learnable but needs far more data than I have.
* **Curated source lists.** Wikipedia's "Reliable sources/Perennial sources" list is a community-maintained, citable alternative to inventing table values (weakness 2). I used its *categories* as a guide but did not import its entries.
* **Method.** Ridge regression (Hoerl & Kennard, 1970); the bootstrap (Efron, 1979); calibration of predicted scores against outcomes (Brier, 1950; Niculescu-Mizil & Caruana, 2005).

**References** *(check against the originals before submitting)*
- Baly, R., Karadzhov, G., Alexandrov, D., Glass, J., Nakov, P. (2018). Predicting Factuality of Reporting and Bias of News Media Sources. *EMNLP 2018*.
- Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review* 78(1).
- Efron, B. (1979). Bootstrap methods: another look at the jackknife. *Annals of Statistics* 7(1).
- Fogg, B. J. et al. (2003). How do users evaluate the credibility of Web sites? A study with over 2,500 participants. *DUX 2003*.
- Hoerl, A. E., Kennard, R. W. (1970). Ridge regression: biased estimation for nonorthogonal problems. *Technometrics* 12(1).
- Ma, J., Saul, L. K., Savage, S., Voelker, G. M. (2009). Beyond blacklists: learning to detect malicious web sites from suspicious URLs. *KDD 2009*.
- Metzger, M. J. (2007). Making sense of credibility on the Web. *JASIST* 58(13).
- Niculescu-Mizil, A., Caruana, R. (2005). Predicting good probabilities with supervised learning. *ICML 2005*.
- Wikipedia, "Reliable sources/Perennial sources".

## 4. Quantitative results

**Protocol.** Weights are fitted *only* on the 56 URLs in `labelled_extra.py` (domains disjoint from the table and from `evaluate.py`). The 24 `evaluate.py` URLs are never used for fitting, so they are a genuine held-out test. Reproduce: `uv run python fit_model.py --report` and `uv run python evaluate.py`.

| Variant (24 held-out URLs) | MAE | Band acc. |
|---|---|---|
| Baseline (table + additive deltas) | 0.142 | 66.7% |
| Model only, no table | 0.131 | 75.0% |
| Model + table prior (shipped) | **0.086** | **87.5%** |

* Model-only already beats the baseline on band accuracy while knowing *no domain at all*; adding the table prior then reduces error on recognised publishers.
* **Cross-validation.** Leave-one-out MAE on the 56 fitting URLs is 0.119, against 0.263 for predicting the mean — the model is learning something real. Leave-one-out over all 80 labelled URLs gives MAE 0.121, band accuracy 72.5% (model only).
* **Calibration** (`evaluate.py`), mean prediction vs mean label per predicted-score bin: [0,0.3) 0.15 vs 0.09; [0.3,0.6) 0.35 vs 0.24; [0.6,0.8) 0.72 vs 0.69; [0.8,1.0] 0.90 vs 0.90. The score is **over-optimistic at the low end** (it predicts 0.15–0.35 where labels average 0.09–0.24) and well-calibrated at the top. It is a *quality estimate*, not a probability; I make no claim that 0.7 means "right 70% of the time".
* **Interval coverage.** The nominal 90% interval contains the label for 21 of 24 URLs (88%). Caution: the residual SD used for recognised publishers was estimated from 12 of those same URLs, so this is mildly optimistic.
* **TABLE_TRUST.** The 0.7 default is a judgment. A sweep on the 12 table-recognised URLs prefers a *higher* trust, but the labels and the table were written by the same person, so that sweep is circular. I kept 0.7 deliberately.

## 5. Honest discussion of remaining failures

| URL | Label | Score | Why it fails |
|---|---|---|---|
| seekingalpha.com/article/… | 0.35 | 0.61 | Looks like a news article on a `.com`. Contributor-submitted content is invisible in the URL. Needs page text. |
| example.com/sponsored/miracle-supplement | 0.10 | 0.33 | Sponsored path and clickbait fire, but the neutral `.com` host and the −0.30 path floor stop the score falling further. |
| biorxiv.org/content/10.1101/… | 0.50 | 0.70 | The table's 0.70 for bioRxiv wins; the preprint feature is diluted by the DOI-shaped path. I did not edit the table after seeing the labels. |
| jamanetwork.com/journals/jama/… | 0.93 | 0.74 | Unknown publisher → only structure to go on, and a `.com` scores modestly. The LLM layer is meant to rescue this case; I could not run it. |
| randomblog.blogspot.com/… | 0.15 | 0.32 | Table 0.25 blended upward by the model. |
| theonion.com/… | 0.05 | 0.22 | Satire is undetectable from a URL; table value 0.05 is pulled up by the 30% model share. |

Structural limits: (1) **URL strings cannot see content**, so a well-formed URL on a good domain hosting a hoax scores high; (2) **`.com` is overloaded**, which is why unknown commercial publishers cluster near 0.5–0.7 with wide intervals; (3) the model can be gamed by an adversary who copies scholarly-looking paths onto a throwaway domain — only the host-based features resist that; (4) labels are subjective (I would defend 0.35 for seekingalpha and some readers would not).

## 6. Novelty beyond a longer table

I claim three things, in decreasing order of strength:
1. **A fitted aggregation with a measured generalisation gain** (0.243 → 0.090 on held-out domains) and an honest train/test separation, rather than more hand-tuned numbers.
2. **Calibrated-ish uncertainty**: a recognised publisher gets a narrower interval than an unrecognised one (tested), which lets the UI say *how much to trust the score*.
3. **Defensive page reader** with SSRF protection, redirect re-validation, size/time limits, and dead-link evidence — tested against a local server, not the live web.

## 7. Threats to validity — what was and was not verified

* **Labels are subjective**, single-annotator (me, in one sitting). The 56 new labels are my judgment and *you should review them*; changing them changes the fit.
* **Design leakage.** I had read the 24 `evaluate.py` labels before choosing features (e.g. `/news-room/`, `/fullarticle`). The weights never saw those URLs, but the feature *ideas* did, so held-out numbers are somewhat optimistic. I also first nudged some table values towards those labels, noticed it, and reverted them: the shipped table is the original baseline table.
* **Small samples.** 56 training and 24 test points: differences of ~0.01 MAE are noise.
* **Not run:** the LLM layer (`--llm`, `tune_weight.py`), live-web fetching, Crossref/OpenAlex retraction lookup (not implemented), Hugging Face deployment. `RULE_WEIGHT = 0.6` is therefore still untested; `tune_weight.py` is ready to test it once `evaluate.py --llm` has produced `llm_scores.json`.
* **Reproduce:** `uv sync && uv run python test_credibility.py` (56 checks pass) and `uv run python evaluate.py`.
