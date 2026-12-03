"""
The protocol at horizons of 10 and 50 cycles with the predictor ALSO left out of the target (lodo_horizon.py).

For each target dataset D and horizon h, everything comes from the other datasets: the predictor (trained
without D), the roughness rule log q = a + b log nu and its margin (fitted on the source validation cells:
their 90% error quantile against the mean first-window roughness of their cells; margin = largest
leave-one-out factor), and the pooled quantile. Over all cells of D, in time order:
  pooled         : pooled source quantile, fixed;
  pooled_online  : quantile tracking from it, the outcome of a forecast known h forecasts later;
  rough          : the guarded start (rule at the cell's first-window roughness, times the margin), fixed;
  rough_online   : the protocol, tracking from the guarded start with the outcome delayed by h;
  *_scaled       : the same tracking with the step eta / h (horizon_calibration.track, round 8);
  own            : the quantile of the other cells of D (leave-one-cell-out; needs labelled cells).
Coverage, coverage of a cell's first 20 forecasts, interval score over own, and the MAE of the network and
of persistence. The same datasets from horizon_calibration.json (predictor trained on all datasets) are
reported next to it.

Output: outputs/horizon_lodo_calibration.json
Run:    python horizon_lodo_calibration.py     (CPU; after lodo_horizon.py)
"""
import glob
import json
import os
import re

import numpy as np

import config
from horizon_calibration import interval_score, track
from interval_metrics import fsq
from label_free_transfer import fit

O = config.OUTPUT_DIR
FIRST = 20
METHODS = ("pooled", "pooled_online", "pooled_scaled", "rough", "rough_online", "rough_scaled", "own")


def first(v, cell):
    out = {}
    for i, c in enumerate(cell):
        out.setdefault(c, v[i])
    return out


def one(path):
    z = np.load(path, allow_pickle=True)
    h = int(z["horizon"])
    ov = np.lexsort((z["cyc_v"], z["cell_v"]))
    oa = np.lexsort((z["cyc"], z["cell"]))
    rv, labv, cellv, nuv = (np.abs(z["y_v"] - z["pred_v"])[ov], z["lab_v"][ov], z["cell_v"][ov], z["rough_v"][ov])
    r, cell, nu = np.abs(z["y"] - z["pred"])[oa], z["cell"][oa], z["rough"][oa]
    rp = np.abs(z["y"] - z["last"])[oa]
    groups = list(np.unique(labv))
    fv = first(nuv, cellv)
    nz = np.array([np.mean([fv[c] for c in np.unique(cellv[labv == g])]) for g in groups])
    coef, margin = fit(nz, np.array([fsq(rv[labv == g]) for g in groups]))
    fa = first(nu, cell)
    q_pool = fsq(rv)
    cells = list(dict.fromkeys(cell))
    res = {m: {"hit": [], "first": [], "e": [], "q": []} for m in METHODS}
    for c in cells:
        s = r[cell == c]
        start = margin * float(np.exp(np.polyval(coef, np.log(max(fa[c], 1e-9)))))
        qs = {"pooled": np.full(len(s), q_pool), "pooled_online": track(s, q_pool, h),
              "pooled_scaled": track(s, q_pool, h, True), "rough": np.full(len(s), start),
              "rough_online": track(s, start, h), "rough_scaled": track(s, start, h, True),
              "own": np.full(len(s), fsq(r[cell != c]))}
        for m, q in qs.items():
            res[m]["hit"].append(s <= q)
            res[m]["first"].append((s <= q)[:FIRST])
            res[m]["e"].append(s)
            res[m]["q"].append(q)
    cat = np.concatenate
    own_is = interval_score(cat(res["own"]["e"]), cat(res["own"]["q"]))
    out = {"horizon": h, "cells": len(cells), "windows": int(len(r)), "margin": margin, "slope": float(coef[0]),
           "mae_network": 100 * float(r.mean()), "mae_persistence": 100 * float(rp.mean())}
    for m, v in res.items():
        out[m] = {"coverage": 100 * float(np.mean(cat(v["hit"]))), "first": 100 * float(np.mean(cat(v["first"]))),
                  "is_over_own": interval_score(cat(v["e"]), cat(v["q"])) / own_is,
                  "cell_min": 100 * float(min(np.mean(x) for x in v["hit"] if len(x) >= FIRST)) if any(len(x) >= FIRST for x in v["hit"]) else None}
    return out


def main():
    shared = json.load(open(os.path.join(O, "horizon_calibration.json")))["results"]
    per = {}
    for p in sorted(glob.glob(os.path.join(O, "lodo_horizon*_*.npz"))):
        m = re.search(r"lodo_horizon(\d+)_([A-Za-z]+)\.npz", os.path.basename(p))
        h, d = m[1], m[2]
        r = one(p)
        r["shared_predictor"] = {k: shared[h]["per_dataset"][d][k]["coverage"] for k in METHODS} if d in shared[h]["per_dataset"] else None
        per.setdefault(h, {})[d] = r
    summ = {}
    for h, v in per.items():
        summ[h] = {}
        for m in METHODS:
            cov = [x[m]["coverage"] for x in v.values()]
            summ[h][m] = {"coverage": float(np.mean(cov)), "min": float(np.min(cov)), "max": float(np.max(cov)),
                          "n_at_least_90": int(sum(c >= 89.95 for c in cov)), "n": len(cov),
                          "first": float(np.mean([x[m]["first"] for x in v.values()])),
                          "is_over_own": float(np.exp(np.mean(np.log([x[m]["is_over_own"] for x in v.values()]))))}
            summ[h][m]["shared_coverage"] = float(np.mean([x["shared_predictor"][m] for x in v.values()]))
            summ[h][m]["shared_min"] = float(np.min([x["shared_predictor"][m] for x in v.values()]))
        summ[h]["mae_network"] = float(np.mean([x["mae_network"] for x in v.values()]))
        summ[h]["mae_persistence"] = float(np.mean([x["mae_persistence"] for x in v.values()]))
        summ[h]["datasets"] = sorted(v)
    with open(os.path.join(O, "horizon_lodo_calibration.json"), "w") as fh:
        json.dump({"per_dataset": per, "summary": summ}, fh, indent=1)
    for h, v in per.items():
        for d, x in v.items():
            print(h, d, x["cells"], round(x["margin"], 2), "MAE", round(x["mae_network"], 2), round(x["mae_persistence"], 2),
                  {m: round(x[m]["coverage"], 1) for m in METHODS}, "shared", x["shared_predictor"] and
                  {m: round(c, 1) for m, c in x["shared_predictor"].items()})
    print(json.dumps(summ, indent=0))


if __name__ == "__main__":
    main()
