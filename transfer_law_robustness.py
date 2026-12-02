"""
Is the error-scale law (transfer_law.py) carried by a few datasets, and is the ratio of 90% quantiles a
better predictor of transferred coverage than simpler scale ratios?

The 333 transfers share datasets, so they are not 333 independent observations. Four checks:

1. Leave one dataset out. For each of the nine populations D (seven laboratory datasets, two vehicle
   manufacturers), the law's curve G is re-estimated without D, and every transfer in which D is the
   source or the target is predicted by that curve. The source enters a prediction only through the
   ratio, so leaving it out of G is a stricter test than transfer_law.py (which leaves out the target).
2. Leave one source out. The same, holding out all transfers whose SOURCE belongs to D.
3. Two-way cluster bootstrap. Populations are resampled with replacement (10,000 times); a transfer
   A->B is weighted by the number of times A and B are drawn (the pooled-source transfers by B alone).
   Gives 95% intervals for R^2 and MAE of the leave-one-dataset-out predictions.
4. Other predictors. The coverage is fitted as 100 * logistic(a + b log x) for x = ratio of 90%
   quantiles, of mean absolute errors, and of error variances, each source over target (validation
   errors). In-sample R^2, adjusted R^2 (two parameters), and R^2 and MAE with all transfers that
   involve the held-out population predicted by a fit without it.

Nothing here is tuned: the transfers, errors and the curve are those of transfer_law.py, rebuilt by its
own collect(); the script checks that they agree with outputs/transfer_law.json.

Output: outputs/transfer_law_robustness.json
Run:    python transfer_law_robustness.py      (CPU, after transfer_law.py)
"""
import json
import os

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import spearmanr

import config
import transfer_law as TL

O = config.OUTPUT_DIR
B = config.N_BOOT
POPS = ["MIT", "RWTH", "XJTU", "BIT", "CALCE", "Oxford", "NASA", "EV1", "EV2"]


class Q(float):
    """A conformal quantile that also carries the mean and variance of the errors it was computed from."""

    def __new__(cls, r):
        q = float.__new__(cls, _fsq(r))
        q.mae, q.var = float(np.mean(r)), float(np.var(r))
        return q


_fsq, _pair = TL.fsq, TL.pair


def pair_with_stats(kind, a, b, qa, qb, rt, split, n_cells=None):
    p = _pair(kind, a, b, qa, qb, rt, split)
    p["mae_ratio"] = qa.mae / qb.mae
    p["var_ratio"] = qa.var / qb.var
    return p


def logistic(lx, a, b):
    return 100 / (1 + np.exp(-(a + b * lx)))


def r2(y, p, w=None):
    w = np.ones_like(y) if w is None else w
    m = np.sum(w * y) / np.sum(w)
    return 1 - float(np.sum(w * (y - p) ** 2) / np.sum(w * (y - m) ** 2))


def stats(y, p):
    return {"r2": r2(y, p), "mae": float(np.mean(np.abs(y - p))),
            "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
            "p90_abs_error": float(np.percentile(np.abs(y - p), 90))}


def main():
    TL.fsq, TL.pair = Q, pair_with_stats
    pairs, scaled = TL.collect()
    TL.fsq, TL.pair = _fsq, _pair
    saved = json.load(open(os.path.join(O, "transfer_law.json")))["pairs"]
    assert len(saved) == len(pairs)
    for p, s in zip(pairs, saved):
        assert (p["source"], p["target"], p["split"]) == (s["source"], s["target"], s["split"])
        assert abs(p["coverage"] - s["coverage"]) < 1e-9 and abs(p["ratio"] / s["ratio"] - 1) < 1e-9
        p["predicted"] = s["predicted"]
    P = [p for p in pairs if p["kind"] != "predictor"]
    src = [TL.base(p["source"]) for p in P]
    tgt = [TL.base(p["target"]) for p in P]
    y = np.array([p["coverage"] for p in P])
    out = {"n_transfers": len(P), "populations": POPS}

    # 1-2: the curve G re-estimated without some populations
    cache = {}

    def law_without(excl):
        excl = frozenset(excl) - {"others"}
        if excl not in cache:
            by = {}
            for g, s, e in scaled:
                if g not in excl:
                    by.setdefault(g, []).append(e)
            cache[excl] = lambda x, by=by: 100 * float(np.mean(
                [np.mean([np.searchsorted(e, x, side="right") / len(e) for e in es]) for es in by.values()]))
        return cache[excl]

    target_out = np.array([p["predicted"] for p in P])
    # every transfer predicted by a curve that has seen neither its source nor its target population
    both_out = np.array([law_without({src[i], tgt[i]})(P[i]["ratio"]) for i in range(len(P))])
    # every transfer predicted by a curve that has not seen its source population
    m = np.array([s in POPS for s in src])
    source_out = np.array([law_without({src[i]})(P[i]["ratio"]) for i in range(len(P))])
    per_pop = {}
    for D in POPS:
        idx = np.array([i for i in range(len(P)) if D in (src[i], tgt[i])])
        per_pop[D] = {"n": len(idx), **stats(y[idx], both_out[idx])}
    out["law"] = {"target_left_out": stats(y, target_out), "source_and_target_left_out": stats(y, both_out),
                  "source_left_out": {**stats(y[m], source_out[m]), "n": int(m.sum())}, "per_population": per_pop,
                  "worst_population_r2": min(v["r2"] for v in per_pop.values()),
                  "nominal_90": stats(y, np.full_like(y, 90.0))}

    # 3: two-way cluster bootstrap over populations
    rng = np.random.default_rng(42)
    si = np.array([POPS.index(s) if s in POPS else -1 for s in src])
    ti = np.array([POPS.index(t) for t in tgt])
    boot = {"r2": [], "mae": [], "r2_target_out": []}
    for _ in range(B):
        c = np.bincount(rng.integers(0, len(POPS), len(POPS)), minlength=len(POPS)).astype(float)
        w = c[ti] * np.where(si >= 0, c[np.maximum(si, 0)], 1.0)
        if w.sum() == 0 or np.unique(y[w > 0]).size < 3:
            continue
        boot["r2"].append(r2(y, both_out, w))
        boot["mae"].append(float(np.sum(w * np.abs(y - both_out)) / w.sum()))
        boot["r2_target_out"].append(r2(y, target_out, w))
    out["cluster_bootstrap"] = {"B": B, "valid": len(boot["r2"]),
                                **{k: {"lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5)),
                                       "median": float(np.median(v))} for k, v in boot.items()}}

    # 4: other scale ratios, logistic fit
    preds = {"quantile_ratio": "ratio", "mae_ratio": "mae_ratio", "variance_ratio": "var_ratio"}
    alt = {}
    for name, key in preds.items():
        lx = np.log(np.array([p[key] for p in P]))
        th, _ = curve_fit(logistic, lx, y, p0=(0.0, 1.0), maxfev=20000)
        fit = logistic(lx, *th)
        n, k = len(y), 2
        cv = np.full(len(P), np.nan)
        for D in POPS:
            hold = np.array([D in (src[i], tgt[i]) for i in range(len(P))])
            t2, _ = curve_fit(logistic, lx[~hold], y[~hold], p0=th, maxfev=20000)
            cv[hold & np.isnan(cv)] = logistic(lx[hold & np.isnan(cv)], *t2)
        r = r2(y, fit)
        alt[name] = {"a": float(th[0]), "b": float(th[1]), "r2": r, "adj_r2": 1 - (1 - r) * (n - 1) / (n - k - 1),
                     "lodo": stats(y, cv), "spearman": float(spearmanr(lx, y)[0])}
    out["alternatives"] = alt
    with open(os.path.join(O, "transfer_law_robustness.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "populations"}, indent=1))


if __name__ == "__main__":
    main()
