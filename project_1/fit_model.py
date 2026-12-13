"""
fit_model.py — learn the structural model's weights from labelled URLs.

    uv run python fit_model.py            # fit on labelled_extra.py, write model_weights.json
    uv run python fit_model.py --report   # also print the experiments quoted in REPORT.md

Why this exists (weakness 6): the baseline added hand-picked numbers. Here the
weights come from ridge regression (Session 06), the penalty strength comes from
leave-one-out cross-validation, and the uncertainty interval comes from a
bootstrap (Session 05). Needs numpy (already installed with streamlit); the
scorer itself does NOT need numpy at run time.

Design choice that matters for honest evaluation: the shipped weights are fitted
ONLY on the 56 URLs in labelled_extra.py. The 24 URLs in evaluate.py are never
used for fitting, so they remain a genuine held-out test. (They did influence
which features I *thought of* — see "Threats to validity" in REPORT.md.)
"""

from __future__ import annotations

import argparse
import json
import random
from typing import List, Tuple

import numpy as np

import credibility as C
from evaluate import LABELLED_URLS
from labelled_extra import EXTRA_LABELLED_URLS

SEED = 676
N_BOOT = 200
ALPHAS = [0.03, 0.1, 0.3, 1.0, 3.0]


def design(rows) -> Tuple[np.ndarray, np.ndarray]:
    X = np.array([[C.extract_features(u)[f] for f in C.FEATURES] for u, _, _ in rows], dtype=float)
    y = np.array([e for _, e, _ in rows], dtype=float)
    return X, y


def ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> Tuple[float, np.ndarray]:
    """Closed-form ridge with an UNPENALISED intercept (centre, solve, un-centre)."""
    xm, ym = X.mean(axis=0), y.mean()
    Xc, yc = X - xm, y - ym
    w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ yc)
    return float(ym - xm @ w), w


def loo_predictions(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    preds = np.empty(len(y))
    for i in range(len(y)):
        mask = np.arange(len(y)) != i
        b, w = ridge(X[mask], y[mask], alpha)
        preds[i] = np.clip(b + X[i] @ w, 0, 1)
    return preds


def mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def band(s: float) -> str:
    return C.score_band(s)[0]


def table_blend(url: str, model_pred: float, trust: float) -> float:
    m = C._match_known_domain(C._normalize_domain(url))
    return model_pred if m is None else trust * m[1] + (1 - trust) * model_pred


def main(report: bool) -> None:
    Xe, ye = design(EXTRA_LABELLED_URLS)
    Xt, yt = design(LABELLED_URLS)

    # 1. choose alpha by leave-one-out on the fitting set only
    loo = {a: mae(loo_predictions(Xe, ye, a), ye) for a in ALPHAS}
    alpha = min(loo, key=loo.get)
    b0, w0 = ridge(Xe, ye, alpha)
    sigma = float(np.std(ye - loo_predictions(Xe, ye, alpha), ddof=1))

    # 2. bootstrap the weights (resample URLs with replacement, refit)
    rng = random.Random(SEED)
    boot = []
    n = len(ye)
    for _ in range(N_BOOT):
        idx = [rng.randrange(n) for _ in range(n)]
        b, w = ridge(Xe[idx], ye[idx], alpha)
        boot.append([round(b, 4)] + [round(float(v), 4) for v in w])

    # 3. table trust + residual SD for recognised domains, from the 24-URL set's
    #    table-matched rows (n is small; see REPORT.md threats to validity)
    pred_test = np.clip(b0 + Xt @ w0, 0, 1)
    known_idx = [i for i, (u, _, _) in enumerate(LABELLED_URLS) if C._match_known_domain(C._normalize_domain(u))]
    sweep = {}
    for t in [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        sweep[t] = mae([table_blend(LABELLED_URLS[i][0], pred_test[i], t) for i in known_idx], yt[known_idx])
    resid = [table_blend(LABELLED_URLS[i][0], pred_test[i], C.TABLE_TRUST) - yt[i] for i in known_idx]
    sigma_known = float(np.std(resid, ddof=1))

    model = {
        "features": C.FEATURES, "alpha": alpha, "intercept": round(b0, 4),
        "weights": [round(float(v), 4) for v in w0], "boot": boot,
        "sigma": round(sigma, 4), "sigma_known": round(sigma_known, 4),
        "fitted_on": f"labelled_extra.py ({n} URLs)", "seed": SEED,
    }
    with open(C.MODEL_PATH, "w", encoding="utf-8") as fh:
        json.dump(model, fh)
    print(f"wrote {C.MODEL_PATH}: alpha={alpha}, sigma={sigma:.3f}, sigma_known={sigma_known:.3f}")

    if not report:
        return

    print("\n== LOO-CV MAE on the fitting set (56 URLs), by ridge alpha ==")
    for a, v in loo.items():
        print(f"  alpha={a:<5} MAE={v:.3f}{'   <- chosen' if a == alpha else ''}")
    print(f"  constant-mean predictor MAE on fitting set: {mae(np.full(n, ye.mean()), ye):.3f}")

    print("\n== Learned weights (positive raises the score) ==")
    for name, w in sorted(zip(C.FEATURES, w0), key=lambda kv: -abs(kv[1])):
        print(f"  {name:<16}{w:+.3f}")
    print(f"  intercept       {b0:+.3f}")

    print("\n== Held-out test: 24 URLs of evaluate.py (never fitted on) ==")
    held = [i for i, (u, _, _) in enumerate(LABELLED_URLS) if i >= 16]  # the 8 'HELD OUT' block
    full_scores = np.array([table_blend(u, p, C.TABLE_TRUST) for (u, _, _), p in zip(LABELLED_URLS, pred_test)])
    for label, p in [("model only (no table)", pred_test), (f"model + table (trust={C.TABLE_TRUST})", full_scores)]:
        print(f"  {label:<34} all-24 MAE={mae(p, yt):.3f}  held-out-8 MAE={mae(p[held], yt[held]):.3f}"
              f"  band acc={np.mean([band(a) == band(b) for a, b in zip(p, yt)]):.1%}")

    print("\n== TABLE_TRUST sweep on the 12 table-recognised URLs (in-sample choice; n=12) ==")
    for t, v in sweep.items():
        print(f"  trust={t:<4} MAE={v:.3f}")

    print("\n== Leave-one-out over all 80 labelled URLs (fit never sees the point it predicts) ==")
    Xa, ya = np.vstack([Xe, Xt]), np.concatenate([ye, yt])
    loo_all = loo_predictions(Xa, ya, alpha)
    print(f"  model only MAE={mae(loo_all, ya):.3f}  band acc={np.mean([band(a) == band(b) for a, b in zip(loo_all, ya)]):.1%}")

    print("\n== Bootstrap interval coverage on the 24 held-out URLs ==")
    cov = 0
    for (u, e, _) in LABELLED_URLS:
        d = C.score_url_detailed(u, use_llm=False, fetch=False)
        lo, hi = d["interval"]
        cov += lo - 1e-9 <= e <= hi + 1e-9
    print(f"  nominal 90%, empirical {cov}/{len(LABELLED_URLS)} = {cov/len(LABELLED_URLS):.0%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    main(ap.parse_args().report)
