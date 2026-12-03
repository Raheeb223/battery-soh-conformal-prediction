"""Sixth review round: a multiplier on every label-free start, intervals for every row, and the external
online rows over all random halves.

A. Frontier of label-free starts. On the seven laboratory datasets left out of training (three seeds), the
   pooled, dataset-balanced, normalized and roughness (no margin) starts are each multiplied by a constant
   k on a grid and updated online (eta 0.1). Each (start, k) gives the mean and worst coverage over
   datasets, the number of datasets at or above 90%, the cells (>= 20 forecasts) below 80%, and the interval
   score relative to own labelled cells. This answers whether a tuned multiplier on a simpler start also
   keeps all seven datasets at 90%, and at what width.
B. Every start of review_round5.py, held fixed and updated, with whole-cell bootstrap intervals of the mean
   and worst coverage over datasets, per-dataset coverage with intervals, and cells below 80%.
C. External datasets over all 20 random halves of the cells (the halves of external_validation.py): every
   fixed and online row of the external tables is the mean over the halves, so fixed and online rows are
   comparable. Bootstrap intervals: whole-cell resamples drawn within each half and pooled over halves.
   Also the first-window start without margin, the absolute interval score, and the outcome-only-every-k-th
   update of deployment_checks.py on every half. `--external` recomputes this part alone.
D. Checks of repeated numbers in the text (exact values printed).

Output: outputs/review_round6.json
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd

import config
import deployment_checks as DC
import review_baselines as RB
import review_round3 as R3
import review_round5 as R5
from interval_metrics import ALPHA, fsq, load
from lodo_transfer import source_split, windows
from online_calibration import W

O, C = config.OUTPUT_DIR, config.CACHE_DIR
N_BOOT, ETA = config.N_BOOT, 0.1
KS = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0)
SWEEP = ("pooled", "balanced", "normalized", "rough")


def track_multi(s, q0):
    """Quantile tracking of Eq. (track) from several starts at once; q0: (K,) -> (K, len(s))."""
    m = pd.Series(s).rolling(W, min_periods=1).max().to_numpy()
    q = np.array(q0, float)
    out = np.empty((len(q), len(s)))
    for t in range(len(s)):
        out[:, t] = q
        q = np.maximum(0.0, q + ETA * m[t] * ((s[t] > q) - ALPHA))
    return out


def starts(rv, labv, cells, first_norm, base, margin):
    s0, mb = R5.starts_for(rv, labv, None, cells, first_norm, base, margin)
    s0["rough"] = dict(base)
    return s0, mb


def configs(s0):
    """name -> (start key, multiplier, mode)."""
    cf = {f"{k}|{m}": (k, 1.0, m) for k in R5.STARTS for m in ("fixed", "update")}
    for k in SWEEP:
        for x in KS:
            cf[f"sweep|{k}|{x:g}"] = (k, x, "update")
    return cf


def run(err, own, cells, s0):
    cf = configs(s0)
    upd = [n for n, (k, x, m) in cf.items() if m == "update"]
    Q = {n: {} for n in cf}
    for c in cells:
        tr = track_multi(err[c], [cf[n][1] * s0[cf[n][0]][c] for n in upd])
        for i, n in enumerate(upd):
            Q[n][c] = tr[i]
        for n, (k, x, m) in cf.items():
            if m == "fixed":
                Q[n][c] = np.full(len(err[c]), x * s0[k][c])
    res = {n: RB.evaluate(err, Q[n], own) for n in cf}
    hits = {n: {c: (int(np.sum(err[c] <= Q[n][c])), len(err[c])) for c in cells} for n in cf}
    return res, hits


def laboratory(df):
    per, hits = {}, {}
    checked = False
    for f in sorted(glob.glob(f"{O}/transfer_*_seed*.npz")):
        m = re.search(r"transfer_([A-Za-z]+)_seed(\d+)", os.path.basename(f))
        if m is None or os.path.basename(f).startswith(("transfer_da_", "transfer_balanced_")):
            continue
        d = m[1]
        z = load(f)
        src, tr, va = source_split(df, d)
        mu, sd = float(z["mu"]), float(z["sd"])
        Xv, _, labv, cellv, _ = windows(src, va, mu, sd)
        tgt = df[df["dataset"] == d]
        Xa, _, _, cella, _ = windows(tgt, set(tgt.cell_id), mu, sd)
        assert np.array_equal(cella, z["cell"])
        Xv, Xa = Xv[:, :, 0] * sd + mu, Xa[:, :, 0] * sd + mu
        r, rv = np.abs(z["y"] - z["source"]).astype(float), np.abs(z["y_v"] - z["source_v"]).astype(float)
        cell = z["cell"]
        cells = list(dict.fromkeys(cell))
        err = RB.by_cell(r, cell, cells)
        own = {c: np.full(len(err[c]), fsq(r[cell != c])) for c in cells}
        groups = list(np.unique(labv))
        qg = np.array([fsq(rv[labv == gg]) for gg in groups])
        nv_first = R3.first_by_cell(R3.rough(Xv), cellv)
        na_first = R3.first_by_cell(R3.rough(Xa), cell)
        nz = np.array([np.mean([nv_first[c] for c in np.unique(cellv[labv == gg])]) for gg in groups])
        coef, margin = R3.fit(nz, qg)
        base = {c: float(np.exp(np.polyval(coef, np.log(max(na_first[c], 1e-9))))) for c in cells}
        nvw, naw = R3.rough(Xv), R3.rough(Xa)
        floor = float(np.quantile(nvw[nvw > 0], 0.01))
        first_norm = R3.first_by_cell(RB.normalized(rv, nvw, naw, floor), cell)
        s0, _ = starts(rv, labv, cells, first_norm, base, margin)
        if not checked:  # the vectorized update reproduces review_round3.track
            c = max(cells, key=lambda c: len(err[c]))
            assert np.allclose(track_multi(err[c], [s0["protocol"][c]])[0], R3.track(err[c], s0["protocol"][c], ETA))
            checked = True
        res, h = run(err, own, cells, s0)
        for k, v in res.items():
            per.setdefault(d, {}).setdefault(k, []).append(v)
        for k, v in h.items():
            for c, hn in v.items():
                hits.setdefault(k, {}).setdefault(d, {}).setdefault(c, []).append(hn)
        print(f"[round6] {os.path.basename(f)}", flush=True)
    summ = R3.summarize(per)
    perd = {d: {k: RB.avg(v) for k, v in x.items()} for d, x in per.items()}
    cells = {k: R5.cell_stats(v) for k, v in hits.items()}
    for k in summ:
        summ[k]["cells_below80"] = cells[k]["cells_below80"]
        summ[k]["mean_lo"], summ[k]["mean_hi"] = cells[k]["mean"]["lo"], cells[k]["mean"]["hi"]
        summ[k]["min_lo"], summ[k]["min_hi"] = cells[k]["min"]["lo"], cells[k]["min"]["hi"]
    return {"summary": summ, "per_dataset": perd,
            "cells": {k: v for k, v in cells.items() if not k.startswith("sweep")}}


def frontier(summ):
    """For each swept start: the smallest k that keeps all seven datasets at 90%, and its cost."""
    out = {}
    for k in SWEEP:
        pts = [{"k": x, **summ[f"sweep|{k}|{x:g}"]} for x in KS]
        ok = [p for p in pts if p["n_at_least_90"] == 7]
        ok0 = [p for p in ok if p["cells_below80"] == 0]
        out[k] = {"points": pts, "first_all7": ok[0] if ok else None, "first_all7_no_cell80": ok0[0] if ok0 else None}
    return out


def lab_margins(df):
    """The margin of the roughness rule as fitted on the six source datasets of each left-out dataset and seed."""
    out = {}
    for f in sorted(glob.glob(f"{O}/transfer_*_seed*.npz")):
        m = re.search(r"transfer_([A-Za-z]+)_seed(\d+)", os.path.basename(f))
        if m is None or os.path.basename(f).startswith(("transfer_da_", "transfer_balanced_")):
            continue
        z = load(f)
        src, tr, va = source_split(df, m[1])
        mu, sd = float(z["mu"]), float(z["sd"])
        Xv, _, labv, cellv, _ = windows(src, va, mu, sd)
        rv = np.abs(z["y_v"] - z["source_v"]).astype(float)
        groups = list(np.unique(labv))
        qg = np.array([fsq(rv[labv == g]) for g in groups])
        nv_first = R3.first_by_cell(R3.rough(Xv[:, :, 0] * sd + mu), cellv)
        nz = np.array([np.mean([nv_first[c] for c in np.unique(cellv[labv == g])]) for g in groups])
        out.setdefault(m[1], []).append(float(R3.fit(nz, qg)[1]))
    return {"per_dataset": {d: float(np.mean(v)) for d, v in out.items()},
            "min": float(min(min(v) for v in out.values())), "max": float(max(max(v) for v in out.values()))}


def cv_multiplier(perd):
    """A multiplier chosen without the target: for each left-out dataset, the smallest k on the grid that keeps
    the other six datasets at or above 90% (the largest k if none does); the target is then scored at it."""
    out = {}
    ds = sorted(perd)
    for k in SWEEP:
        cov = {d: [perd[d][f"sweep|{k}|{x:g}"]["coverage"] for x in KS] for d in ds}
        isr = {d: [perd[d][f"sweep|{k}|{x:g}"]["is_over_own"] for x in KS] for d in ds}
        pick, c, s = {}, [], []
        for d in ds:
            ok = [i for i in range(len(KS)) if all(cov[e][i] >= 89.95 for e in ds if e != d)]
            i = ok[0] if ok else len(KS) - 1
            pick[d] = {"k": KS[i], "reached": bool(ok), "coverage": cov[d][i], "is_over_own": isr[d][i]}
            c.append(cov[d][i])
            s.append(isr[d][i])
        out[k] = {"per_dataset": pick, "coverage": float(np.mean(c)), "min": float(np.min(c)),
                  "n_at_least_90": int(sum(v >= 89.95 for v in c)),
                  "is_over_own": float(np.exp(np.mean(np.log(s))))}
    return out


def external(pred_file, result_file, V):
    P = dict(np.load(os.path.join(O, pred_file), allow_pickle=True))
    xv = json.load(open(os.path.join(O, result_file)))
    law = json.load(open(os.path.join(O, "label_free_law_frozen.json")))
    a, b, margin = law["intercept"], law["slope"], law["guard_margin"]
    floor = float(np.quantile(V["nu"][V["nu"] > 0], 0.01))
    r_all = np.abs(P["y"].astype(float) - P["pred"].astype(float))
    cells = np.unique(P["cell"])
    rng = np.random.default_rng(0)
    halves, boot = [], {}
    nb = N_BOOT // len(xv["runs"])
    for s, x in enumerate(xv["runs"]):
        perm = rng.permutation(cells)
        cal, test = perm[: len(perm) // 2], perm[len(perm) // 2:]
        assert abs(fsq(r_all[np.isin(P["cell"], cal)]) - x["q_own"]) < 1e-9, "halves differ from external_validation.py"
        k = np.isin(P["cell"], test)
        order = np.lexsort((P["cycle"][k], P["cell"][k]))
        y, pred, X, cell = (P[n][k][order] for n in ("y", "pred", "x", "cell"))
        r = np.abs(y.astype(float) - pred.astype(float))
        cs = list(dict.fromkeys(cell))
        err = RB.by_cell(r, cell, cs)
        own = {c: np.full(len(err[c]), x["q_own"]) for c in cs}
        naw = R3.rough(X.astype(float))
        first = R3.first_by_cell(naw, cell)
        base = {c: float(np.exp(a + b * np.log(max(first[c], 1e-9)))) for c in cs}
        first_norm = R3.first_by_cell(RB.normalized(V["r"], V["nu"], naw, floor), cell)
        s0, _ = starts(V["r"], V["lab"], cs, first_norm, base, margin)
        s0["pre_free"] = {c: x["q_label_free"] for c in cs}
        s0["pre_guard"] = {c: x["q_label_free"] * margin for c in cs}
        s0["own"] = {c: x["q_own"] for c in cs}
        s0["first_free"] = dict(base)  # each cell's first window, no margin
        names = [f"{k}|{m}" for k in R5.STARTS + ("first_free", "pre_free", "pre_guard", "own")
                 for m in ("fixed", "update")]
        Q = {}
        for n in names:
            k, m = n.split("|")
            Q[n] = {c: (np.full(len(err[c]), s0[k][c]) if m == "fixed" else R3.track(err[c], s0[k][c], ETA))
                    for c in cs}
        res = {n: RB.evaluate(err, Q[n], own) for n in names}
        e_all = np.concatenate([err[c] for c in cs])
        for n in names:
            res[n]["is"] = RB.interval_score(e_all, np.concatenate([Q[n][c] for c in cs]))
        # outcome only after every k-th forecast, from the planned start (deployment_checks.py, split 0 only)
        for kk in DC.SPARSE:
            qk = {c: DC.track(err[c], s0["pre_guard"][c], kk) for c in cs}
            res[f"sparse|{kk}"] = {"coverage": DC.coverage(err, qk), "first": float("nan"), "is_over_own": float("nan"),
                                   "is": float("nan")}
        assert abs(res["sparse|1"]["coverage"] - res["pre_guard|update"]["coverage"]) < 1e-9
        halves.append(res)
        pick = np.random.default_rng(100 + s).integers(0, len(cs), size=(nb, len(cs)))
        nn = np.array([len(err[c]) for c in cs])
        for n in names:  # sparse rows: no bootstrap
            hh = np.array([int(np.sum(err[c] <= Q[n][c])) for c in cs])
            boot.setdefault(n, []).append(100 * hh[pick].sum(1) / nn[pick].sum(1))
        if s == 0:
            first_half = res
    out = {}
    for n in halves[0]:
        cov = [h[n]["coverage"] for h in halves]
        if n.startswith("sparse|"):
            out[n] = {"coverage": float(np.mean(cov)), "min_half": float(np.min(cov)), "max_half": float(np.max(cov)),
                      "first_half_coverage": first_half[n]["coverage"], "is_over_own": float("nan"),
                      "is": float("nan")}
            continue
        bb = np.concatenate(boot[n])
        out[n] = {"coverage": float(np.mean(cov)), "min_half": float(np.min(cov)), "max_half": float(np.max(cov)),
                  "lo": float(np.percentile(bb, 2.5)), "hi": float(np.percentile(bb, 97.5)),
                  "first": float(np.mean([h[n]["first"] for h in halves])),
                  "is_over_own": float(np.mean([h[n]["is_over_own"] for h in halves])),
                  "is": float(np.mean([h[n]["is"] for h in halves])),
                  "first_half_coverage": first_half[n]["coverage"]}
    out["n_halves"] = len(halves)
    return out


def checks():
    """Exact values of numbers that repeat in the text, to tell coincidence from a copying error."""
    r5 = json.load(open(os.path.join(O, "review_round5.json")))
    law = json.load(open(os.path.join(O, "label_free_law_frozen.json")))
    reg = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_registry.json")))
    rv = reg.get("values", reg)
    return {"ratio_error_p90_factor": r5["diagnostic"]["ratio_error"]["p90_factor"],
            "frozen_margin": law["guard_margin"],
            "pool_fixed_mean_lo": r5["laboratory"]["cells"]["pooled|fixed"]["mean"]["lo"],
            "transfer_coverage_q25": float(np.percentile(
                [p["coverage"] for p in json.load(open(os.path.join(O, "transfer_law.json")))["pairs"]
                 if p["kind"] != "predictor"], 25)),
            "registry_RbCovQLo": rv.get("RbCovQLo")}


def main():
    df = pd.read_pickle(os.path.join(C, "soh_table.pkl"))
    V = R3.lab_validation_x()
    out = {"external": {"HUST": external("external_hust_predictions.npz", "external_validation.json", V),
                        "Tongji": external("external_tongji_predictions.npz", "external_validation_tongji.json", V)}}
    for n, e in out["external"].items():
        print(n, {k: (round(v["coverage"], 1), round(v["first_half_coverage"], 1), round(v["is_over_own"], 2))
                  for k, v in e.items() if isinstance(v, dict)})
    out["laboratory"] = laboratory(df)
    out["frontier"] = frontier(out["laboratory"]["summary"])
    out["cv_multiplier"] = cv_multiplier(out["laboratory"]["per_dataset"])
    out["checks"] = checks()
    out["lab_margins"] = lab_margins(df)
    for k, v in out["laboratory"]["summary"].items():
        print("lab", k, {a: round(b, 2) for a, b in v.items()})
    for k, v in out["frontier"].items():
        print("frontier", k, v["first_all7"] and (v["first_all7"]["k"], round(v["first_all7"]["is_over_own"], 2)),
              v["first_all7_no_cell80"] and (v["first_all7_no_cell80"]["k"], round(v["first_all7_no_cell80"]["is_over_own"], 2)))
    print("checks", out["checks"])
    with open(os.path.join(O, "review_round6.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    import sys
    if "--external" in sys.argv:  # recompute only part C, the other parts unchanged
        P = os.path.join(O, "review_round6.json")
        out = json.load(open(P))
        V = R3.lab_validation_x()
        out["external"] = {"HUST": external("external_hust_predictions.npz", "external_validation.json", V),
                           "Tongji": external("external_tongji_predictions.npz", "external_validation_tongji.json", V)}
        for n, e in out["external"].items():
            print(n, {k: (round(v["coverage"], 1), round(v["first_half_coverage"], 1), round(v["is_over_own"], 2),
                          round(v["is"], 3)) for k, v in e.items() if isinstance(v, dict)})
        with open(P, "w") as fh:
            json.dump(out, fh, indent=1)
    elif "--post" in sys.argv:  # recompute the parts derived from saved results, the runs unchanged
        P = os.path.join(O, "review_round6.json")
        out = json.load(open(P))
        out["frontier"] = frontier(out["laboratory"]["summary"])
        out["cv_multiplier"] = cv_multiplier(out["laboratory"]["per_dataset"])
        out["checks"] = checks()
        out["lab_margins"] = lab_margins(pd.read_pickle(os.path.join(C, "soh_table.pkl")))
        print(out["lab_margins"])
        print(json.dumps({k: {a: b for a, b in v.items() if a != "per_dataset"} for k, v in out["cv_multiplier"].items()}))
        with open(P, "w") as fh:
            json.dump(out, fh, indent=1)
    else:
        main()
