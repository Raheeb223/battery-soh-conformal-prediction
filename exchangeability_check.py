"""
How much do overlapping windows and the cell structure affect the calibration quantile?

Split conformal prediction assumes exchangeable scores. Windows of one cell overlap and share that
cell's error level, so the scores are at best hierarchically exchangeable: cells exchangeable, windows
within a cell dependent. For every split and dataset this script reports

  diagnostics: lag-1 autocorrelation of the signed errors within cells; intraclass correlation (ICC) of
               the absolute errors by cell (one-way ANOVA); the effective number of calibration windows
               n / (1 + (m0 - 1) ICC), with m0 the size-weighted mean number of windows per cell;
  quantiles  : window   : all windows, equal weight (the paper's groupwise calibration);
               thinned  : one window in 20, so the input windows of one cell do not overlap;
               cell     : every cell the same total weight (CDF pooling, Dunn et al. 2023);
               hcp      : hierarchical conformal prediction (Lee, Barber and Willett), the cell-weighted
                          quantile with an extra cell of infinite score, which keeps a finite-sample
                          guarantee for a window of a new exchangeable cell. With K calibration cells it
                          is finite only if K/(K+1) >= 1-alpha, i.e. K >= 9 for 90%;
  coverage   : over test windows, and averaged over test cells (each cell the same weight), which is
               the quantity the hierarchical guarantee is about.

Output: outputs/exchangeability_check.json
Run:    python exchangeability_check.py
"""
import json
import os

import numpy as np

import config
from interval_metrics import ALPHA, DATASETS, SPLITS, files, fsq, load

STRIDE = config.INPUT_WINDOW


def weighted_quantile(r, w, level):
    i = np.argsort(r)
    c = np.cumsum(w[i])
    k = np.searchsorted(c, level - 1e-12)
    return float(r[i][k]) if k < len(r) else float("inf")


def quantiles(r, cell):
    u, n = np.unique(cell, return_counts=True)
    size = dict(zip(u, n))
    K = len(u)
    w = np.array([1 / size[c] for c in cell])
    keep = np.concatenate([np.where(cell == c)[0][::STRIDE] for c in u])
    return {"window": fsq(r), "thinned": fsq(r[keep]), "cell": weighted_quantile(r, w / K, 1 - ALPHA),
            "hcp": weighted_quantile(r, w / (K + 1), 1 - ALPHA)}


def icc(r, cell):
    u = np.unique(cell)
    g = [r[cell == c] for c in u]
    n, K = len(r), len(g)
    if K < 2 or n <= K:
        return None, None
    ni = np.array([len(x) for x in g], float)
    m = np.array([x.mean() for x in g])
    msb = np.sum(ni * (m - r.mean()) ** 2) / (K - 1)
    msw = sum(((x - x.mean()) ** 2).sum() for x in g) / (n - K)
    n0 = (n - (ni ** 2).sum() / n) / (K - 1)
    rho = float(np.clip((msb - msw) / (msb + (n0 - 1) * msw), 0, 1))
    return rho, float(n / (1 + ((ni ** 2).sum() / n - 1) * rho))


def lag1(e, cell):
    a = []
    for c in np.unique(cell):
        x = e[cell == c]
        if len(x) > 10 and x.std() > 0:
            a.append(np.corrcoef(x[:-1], x[1:])[0, 1])
    return float(np.median(a)) if a else None


def main():
    out = {}
    for s in SPLITS:
        c, v, t = (load(p) for p in files(s))
        ev, et = v["y_val"] - v["mean_pred"], t["y_test"] - t["mean_pred"]
        for d in DATASETS:
            a, b = c["lab_val"] == d, c["lab_test"] == d
            if not a.any() or not b.any():
                continue
            rv, rt, cv, ct = np.abs(ev[a]), np.abs(et[b]), c["cell_val"][a], c["cell_test"][b]
            rho, neff = icc(rv, cv)
            q = quantiles(rv, cv)
            r = {"n_windows": int(a.sum()), "n_cells": int(len(np.unique(cv))), "lag1": lag1(ev[a], cv),
                 "icc": rho, "n_eff": neff, "q": {k: x / q["window"] for k, x in q.items()}}
            for k, x in q.items():
                ok = rt <= x
                r.setdefault("coverage", {})[k] = 100 * float(ok.mean())
                r.setdefault("cell_coverage", {})[k] = 100 * float(np.mean([ok[ct == z].mean() for z in np.unique(ct)]))
            out.setdefault(d, {})[str(s)] = r
    summary = {}
    for d, by in out.items():
        g = lambda f: [f(r) for r in by.values() if f(r) is not None]  # noqa: E731
        summary[d] = {"n_cells": float(np.mean(g(lambda r: r["n_cells"]))),
                      "n_windows": float(np.mean(g(lambda r: r["n_windows"])))}
        for k in ("lag1", "icc", "n_eff"):
            x = g(lambda r: r[k])
            summary[d][k] = float(np.mean(x)) if x else None
        for k in ("window", "thinned", "cell", "hcp"):
            qs = [r["q"][k] for r in by.values()]
            summary[d][k] = {"finite_splits": int(np.sum(np.isfinite(qs))),
                             "q_ratio": float(np.mean(qs)) if np.all(np.isfinite(qs)) else None,
                             "coverage": float(np.mean(g(lambda r: r["coverage"][k]))),
                             "cell_coverage": float(np.mean(g(lambda r: r["cell_coverage"][k]))),
                             "dev": float(np.mean([abs(r["coverage"][k] - 90) for r in by.values()]))}
    with open(os.path.join(config.OUTPUT_DIR, "exchangeability_check.json"), "w") as fh:
        json.dump({"per_split": out, "summary": summary}, fh, indent=1)
    for d, v in summary.items():
        print(d, json.dumps({k: (round(x, 2) if isinstance(x, float) else
                                 {a: (round(y, 2) if y is not None else None) for a, y in x.items()}
                                 if isinstance(x, dict) else x) for k, x in v.items()}))


if __name__ == "__main__":
    main()
