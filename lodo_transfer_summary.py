"""
Analyses the predictions saved by lodo_transfer.py (left-out datasets, one common scale, SOH units).

For every target, seed and method (persistence, source-only, DANN, fine-tuned on 3 / all training
cells) it reports MAE, coverage, width and interval score in SOH percentage points on the main split's
test cells, with the half-width from the source datasets' validation cells ("others": source and
DANN only) or from the target's validation cells ("own"), next to the main model (trained on every
dataset, its own validation cells).

Decomposition of the interval-score gap between the uncalibrated-for-the-target source model and the
main model, per target, averaged over seeds:
    IS(source, others) - IS(main, own) = [IS(source, others) - IS(source, own)]   calibration part
                                       + [IS(source, own) - IS(main, own)]        prediction-model part

Width ratio source/main with own cells: per seed, per target split (the source model never saw any
target cell, so any of the five splits can be used; the main model of the same split is the
reference), and a 95% bootstrap interval that resamples the validation cells for both quantiles
together on the main split and pools the seeds.

Output: outputs/lodo_transfer_summary.json
Run:    python lodo_transfer_summary.py
"""
import glob
import json
import os
import re

import numpy as np

import config
from interval_metrics import DATASETS, SPLITS, files, fsq, load, metrics, residuals

KEYS = ["mae", "coverage", "width", "interval_score"]
B = config.N_BOOT


def mean_range(x):
    x = [float(v) for v in x]
    return {"mean": float(np.mean(x)), "min": min(x), "max": max(x), "all": x}


def main():
    rng = np.random.default_rng(0)
    caches = {s: load(files(s)[0]) for s in SPLITS}
    R = {s: residuals(s) for s in SPLITS}
    out = {}
    for d in DATASETS:
        runs = sorted(glob.glob(os.path.join(config.OUTPUT_DIR, f"transfer_{d}_seed*.npz")))
        if not runs:
            continue
        cells = {s: {p: np.unique(caches[s][f"cell_{p}"][caches[s][f"lab_{p}"] == d]) for p in ("val", "test")}
                 for s in SPLITS}
        x = R[42][d]
        q_main = fsq(x["rv"])
        m_main = metrics(x["rt"], q_main)
        rows, ratios, boots, split_cov = {}, [], [], []
        for f in runs:
            z = load(f)
            t, v = np.isin(z["cell"], cells[42]["test"]), np.isin(z["cell"], cells[42]["val"])
            assert t.sum() == len(x["rt"]) and v.sum() == len(x["rv"]), d
            r = {"persistence": np.abs(z["y"] - z["last"])}
            for k in ("source", "dann", "ft_few", "ft_all"):
                if k in z.files:
                    r[k] = np.abs(z["y"] - z[k])
            rv = {k: np.abs(z["y_v"] - z[f"{k}_v"]) for k in ("source", "dann") if f"{k}_v" in z.files}
            da = f.replace("transfer_", "transfer_da_")
            if os.path.exists(da):   # transfer_da_sensitivity.py
                zd = load(da)
                for k in ("dann_weak", "mmd"):
                    r[k], rv[k] = np.abs(z["y"] - zd[k]), np.abs(z["y_v"] - zd[f"{k}_v"])
            for k, e in r.items():
                rows.setdefault(f"{k}/own", []).append(metrics(e[t], fsq(e[v])))
                if k in rv:
                    rows.setdefault(f"{k}/others", []).append(metrics(e[t], fsq(rv[k])))
            e, c = r["source"], z["cell"]
            for s in SPLITS:
                tv, tt = np.isin(c, cells[s]["val"]), np.isin(c, cells[s]["test"])
                if not tv.any() or not tt.any():
                    continue
                q = fsq(e[tv])
                ratios.append(q / fsq(R[s][d]["rv"]))
                split_cov.append(100 * float(np.mean(e[tt] <= q)))
            u = cells[42]["val"]
            if len(u) >= 2:
                idx = {k: (e[c == k], x["rv"][x["cv"] == k]) for k in u}
                for _ in range(B):
                    p = rng.choice(u, len(u))
                    boots.append(fsq(np.concatenate([idx[k][0] for k in p])) /
                                 fsq(np.concatenate([idx[k][1] for k in p])))
        agg = {m: {k: mean_range([a[k] for a in v]) for k in KEYS} for m, v in rows.items()}
        g = lambda m: agg[m]["interval_score"]["mean"]  # noqa: E731
        cal, mod = g("source/others") - g("source/own"), g("source/own") - m_main["interval_score"]
        out[d] = {"n_test_cells": len(cells[42]["test"]), "seeds": [int(re.search(r"seed(\d+)", f)[1]) for f in runs],
                  "main": m_main, "methods": agg,
                  "decomposition": {"total": cal + mod, "calibration": cal, "model": mod},
                  "width_ratio_main_split": agg["source/own"]["width"]["mean"] / m_main["width"],
                  "mae_ratio": agg["source/own"]["mae"]["mean"] / m_main["mae"],
                  "width_ratio_all": mean_range(ratios),
                  "width_ratio_ci": [float(a) for a in np.percentile(boots, [2.5, 97.5])] if boots else None,
                  "own_coverage_all": mean_range(split_cov)}
        print(f"\n{d} main", {k: round(v, 2) for k, v in m_main.items()}, "seeds", out[d]["seeds"])
        for m, a in agg.items():
            print(f"  {m:18s}", "  ".join(f"{k} {a[k]['mean']:.2f} [{a[k]['min']:.2f},{a[k]['max']:.2f}]" for k in KEYS))
        print("  decomposition", {k: round(v, 2) for k, v in out[d]["decomposition"].items()},
              "ratio", round(out[d]["width_ratio_main_split"], 2), out[d]["width_ratio_ci"],
              {k: round(v, 2) for k, v in out[d]["width_ratio_all"].items() if k != "all"})
    with open(os.path.join(config.OUTPUT_DIR, "lodo_transfer_summary.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
