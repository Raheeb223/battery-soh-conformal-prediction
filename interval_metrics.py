"""
Accuracy, coverage, width and interval score of the main model and of the field models, all in SOH
percentage points, with cell-level bootstrap intervals for the coverage of every dataset.

Interval score (Gneiting and Raftery 2007) for a central (1-alpha) interval [l, u]:
    S = (u - l) + (2/alpha) (l - y)+ + (2/alpha) (y - u)+ ,  lower is better.

Coverage interval. The unit is the physical cell. For each dataset the test cells of the five splits are
collected, each distinct cell with its covered and total windows summed over the splits in which it is
a test cell, and distinct cells are resampled with replacement. This gives an interval for every
dataset, including those with one test cell per split; with few distinct cells it is only indicative.

Output: outputs/interval_metrics.json
Run:    python interval_metrics.py
"""
import json
import os

import numpy as np

import config

ALPHA = config.CONFORMAL_ALPHA
SPLITS = [42, 43, 44, 45, 46]
DATASETS = ["MIT", "RWTH", "XJTU", "BIT", "CALCE", "Oxford", "NASA"]
FIELD = ["EV1", "EV2"]
B = config.N_BOOT


def fsq(r):
    n = len(r)
    return float(np.quantile(r, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n)))


def interval_score(r, h):
    return float(np.mean(2 * h + (2 / ALPHA) * np.maximum(r - h, 0)))


def metrics(r, h):
    """r: absolute errors, h: half-width, both in SOH units; returned in percentage points."""
    return {"mae": 100 * float(np.mean(r)), "coverage": 100 * float(np.mean(r <= h)), "width": 200 * float(h),
            "interval_score": 100 * interval_score(r, h)}


def files(s):
    out, cache = config.OUTPUT_DIR, config.CACHE_DIR
    if s == 42:
        return (f"{cache}/processed.npz", f"{out}/conformal_groupwise_predictions_val.npz",
                f"{out}/conformal_groupwise_predictions.npz")
    return (f"{cache}/processed_split{s}.npz", f"{out}/split{s}_groupwise_predictions_val.npz",
            f"{out}/split{s}_groupwise_predictions.npz")


def load(p):
    return np.load(p, allow_pickle=True)


def residuals(s):
    """Per dataset: absolute errors (SOH units) and cells of validation and test windows; the pooled
    z-unit quantile; persistence errors."""
    c, v, t = (load(p) for p in files(s))
    std = c["soh_std"].item()
    assert np.array_equal(c["y_test"], t["y_test"]) and len(c["y_val"]) == len(v["y_val"])
    rv, rt = np.abs(v["y_val"] - v["mean_pred"]), np.abs(t["y_test"] - t["mean_pred"])
    out = {"q_pooled_z": fsq(rv)}
    for d in DATASETS:
        mv, mt = c["lab_val"] == d, c["lab_test"] == d
        out[d] = {"std": std[d], "rv": rv[mv] * std[d], "rt": rt[mt] * std[d], "cv": c["cell_val"][mv],
                  "ct": c["cell_test"][mt],
                  "pv": np.abs(c["y_val"][mv] - c["X_val"][mv][:, -1, 0]) * std[d],
                  "pt": np.abs(c["y_test"][mt] - c["X_test"][mt][:, -1, 0]) * std[d]}
    return out


def distinct_cell_ci(per_split, rng):
    """per_split: list of (covered 0/1 array, cell array). Returns (n cells, lower, upper) in percent."""
    cov, tot = {}, {}
    for k, c in per_split:
        for x in np.unique(c):
            cov[x] = cov.get(x, 0) + k[c == x].sum()
            tot[x] = tot.get(x, 0) + (c == x).sum()
    names = sorted(cov)
    a, n = np.array([cov[x] for x in names], float), np.array([tot[x] for x in names], float)
    i = rng.integers(0, len(names), (B, len(names)))
    b = 100 * a[i].sum(1) / n[i].sum(1)
    return {"n_distinct_cells": len(names), "coverage_all": 100 * float(a.sum() / n.sum()),
            "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5))}


def main_model():
    rng = np.random.default_rng(0)
    res, hits = {}, {}
    for s in SPLITS:
        R = residuals(s)
        for d in DATASETS:
            x = R[d]
            if len(x["rv"]) == 0 or len(x["rt"]) == 0:
                continue
            q = {"pooled": R["q_pooled_z"] * x["std"], "groupwise": fsq(x["rv"])}
            for m, h in q.items():
                res.setdefault(d, {}).setdefault(m, {})[str(s)] = metrics(x["rt"], h)
                hits.setdefault(d, {}).setdefault(m, []).append((x["rt"] <= h, x["ct"]))
            res[d].setdefault("persistence", {})[str(s)] = metrics(x["pt"], fsq(x["pv"]))
    out = {}
    for d in res:
        out[d] = {}
        for m, by in res[d].items():
            out[d][m] = {"per_split": by,
                         "mean": {k: float(np.mean([v[k] for v in by.values()])) for k in next(iter(by.values()))}}
            if m in hits[d]:
                out[d][m]["ci"] = distinct_cell_ci(hits[d][m], rng)
    return out


def field():
    rng = np.random.default_rng(1)
    o, c = config.OUTPUT_DIR, config.CACHE_DIR
    lab = load(f"{o}/conformal_groupwise_predictions_val.npz")
    q_lab = fsq(np.abs(lab["y_val"] - lab["mean_pred"]))
    lab_std = load(f"{c}/processed.npz")["soh_std"].item()
    res, hits = {}, {}
    for s in SPLITS:
        sfx = "" if s == 42 else f"_split{s}"
        cache = load(f"{c}/field_processed{sfx}.npz")
        std = cache["soh_std"].item()
        runs = {"field_model": (f"{o}/field{sfx}_val.npz", f"{o}/field{sfx}_test.npz")}
        if s == 42:
            runs["lab_model"] = (f"{o}/field_labmodel_val.npz", f"{o}/field_labmodel_test.npz")
        for name, (pv, pt) in runs.items():
            v, t = load(pv), load(pt)
            for d in FIELD:
                a, b = v["lab_val"] == d, t["lab_test"] == d
                rv = np.abs(v["y_val"] - v["mean_pred"])[a] * std[d]
                rt = np.abs(t["y_test"] - t["mean_pred"])[b] * std[d]
                q = {"own": fsq(rv)}
                if name == "lab_model":
                    q["lab_quantile"] = q_lab * std[d]
                for m, h in q.items():
                    key = f"{name}/{m}"
                    res.setdefault(d, {}).setdefault(key, {})[str(s)] = metrics(rt, h)
                    hits.setdefault(d, {}).setdefault(key, []).append((rt <= h, t["cell_test"][b]))
        for d in FIELD:
            a, b = cache["lab_val"] == d, cache["lab_test"] == d
            pv = np.abs(cache["y_val"][a] - cache["X_val"][a][:, -1, 0]) * std[d]
            pt = np.abs(cache["y_test"][b] - cache["X_test"][b][:, -1, 0]) * std[d]
            res[d].setdefault("persistence/own", {})[str(s)] = metrics(pt, fsq(pv))
    out = {d: {m: {"per_split": by,
                   "mean": {k: float(np.mean([v[k] for v in by.values()])) for k in next(iter(by.values()))},
                   **({"ci": distinct_cell_ci(hits[d][m], rng)} if m in hits[d] else {})}
               for m, by in res[d].items()} for d in res}
    # Noise: median absolute event-to-event (cycle-to-cycle) SOH change, test inputs, main split, in points.
    noise = {}
    for p, names in ((f"{c}/processed.npz", DATASETS), (f"{c}/field_processed.npz", FIELD)):
        z = load(p)
        for d in names:
            X = z["X_test"][z["lab_test"] == d][:, :, 0] * z["soh_std"].item()[d]
            noise[d] = 100 * float(np.median(np.abs(np.diff(X, axis=1))))
    return out, noise, {d: 100 * lab_std[d] for d in lab_std}


if __name__ == "__main__":
    f, noise, stds = field()
    res = {"alpha": ALPHA, "splits": SPLITS, "main": main_model(), "field": f, "median_abs_step": noise,
           "soh_std_points": stds}
    with open(os.path.join(config.OUTPUT_DIR, "interval_metrics.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    for d, v in res["main"].items():
        for m in ("pooled", "groupwise", "persistence"):
            print(f"{d:7s}{m:12s}", {k: round(x, 2) for k, x in v[m]["mean"].items()}, v[m].get("ci"))
    for d, v in f.items():
        for m in v:
            print(d, m, {k: round(x, 2) for k, x in v[m]["mean"].items()}, v[m].get("ci"))
    print(noise)
