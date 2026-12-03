"""Fifth review round: the diagnostic as a practitioner would use it, stronger baselines, and other starts.

A. Realistic diagnostic. The scale ratio rho = q_source / q_target needs the target's own quantile, which a
   practitioner does not have. Here every one of the 333 transfers is also scored with the realistic ratio
   rho_hat = q_source / q_hat_target, where q_hat_target is the roughness half-width of the target's group
   from the rule fitted without that group (label_free_transfer.json; for condition transfers the
   half-width of the whole dataset or manufacturer stands in for the condition). Predictors of coverage
   from the ratio: G (fitted without the target group), nominal 90%, a half-normal and a Laplace error
   shape (no fitted parameter), and a logistic and an isotonic fit in log ratio, both fitted without the
   target group (population-held-out cross-validation). The under-coverage flag (predicted < 80% for
   transfers covering < 80%) is reported at the fixed threshold and with the threshold chosen by Youden's
   index on the other populations only.
B. Margin as a prediction bound. log q = a + b log nu over the nine groups; the one-sided upper prediction
   bound of a new population (t distribution, 7 degrees of freedom) at 90% and 95%, its leave-one-group-out
   exceedance, and its value at HUST and Tongji, beside the frozen margin (largest leave-one-out factor).
C. Other label-free starts on the seven laboratory datasets left out of training and on HUST and Tongji,
   each held fixed and updated online (eta 0.1): pooled quantile; dataset-balanced (median of the source
   datasets' quantiles); the same times a margin (largest leave-one-out factor among the source datasets);
   the 75th percentile of the source datasets' quantiles; normalized conformal at each cell's first
   window; and the roughness start with its margin (the protocol).
D. Uncertainty and cells. 95% whole-cell bootstrap intervals of coverage per dataset and of the mean and
   minimum over datasets; cell-weighted coverage (mean of per-cell coverage, cells with >= 20 forecasts),
   its 5th percentile, and the worst cell.
E. Decisions. Expected cost per cell, r * (share of cells acted on late) + (share of a cell's service given
   up), swept over the cost ratio r, for each interval; the ratio at which the protocol and the update from
   the pooled start break even.
F. Median coverage of the transfers by kind of shift.

Output: outputs/review_round5.json
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import norm
from scipy.stats import t as student
from sklearn.isotonic import IsotonicRegression

import config
import review_baselines as RB
import review_round3 as R3
import transfer_law as TL
from interval_metrics import DATASETS, FIELD, SPLITS, fsq, load, residuals
from lodo_transfer import source_split, windows

O, C = config.OUTPUT_DIR, config.CACHE_DIR
N_BOOT, MINF = config.N_BOOT, 20
STARTS = ("pooled", "balanced", "balanced_margin", "p75", "normalized", "protocol")


# ---------------------------------------------------------------- A. realistic diagnostic
def scaled_errors():
    out = []
    for s in SPLITS:
        R = residuals(s)
        for d in DATASETS:
            if len(R[d]["rv"]) and len(R[d]["rt"]):
                out.append((d, s, np.sort(R[d]["rt"] / fsq(R[d]["rv"]))))
        F = TL.field_arrays(s, "field")
        for d in FIELD:
            out.append((d, s, np.sort(F["test"][d] / fsq(F["val"][d]))))
    return out


def logistic(x, a, b):
    return 100 / (1 + np.exp(-(a + b * x)))


def scores(y, p):
    uns = (y > 1) & (y < 99)
    a = np.abs(y - p)
    return {"mae_all": float(np.mean(a)), "mae_unsat": float(np.mean(a[uns])),
            "within10_unsat": 100 * float(np.mean(a[uns] <= 10)),
            "r2_all": 1 - float(np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))}


def flags(y, p, grp):
    under = y < 80
    fixed = p < 80
    cv = np.zeros(len(y), bool)
    grid = np.arange(40, 99, 1.0)
    for g in np.unique(grp):
        tr = grp != g
        j = [np.mean(p[tr & under] < t) + np.mean(p[tr & ~under] >= t) - 1 for t in grid]
        cv[~tr] = p[~tr] < grid[int(np.argmax(j))]

    def ss(f):
        return {"sensitivity": 100 * float(np.mean(f[under])), "specificity": 100 * float(np.mean(~f[~under]))}
    return {"fixed80": ss(fixed), "cv_youden": ss(cv)}


def diagnostic():
    tl = json.load(open(os.path.join(O, "transfer_law.json")))
    pairs = [p for p in tl["pairs"] if p["kind"] != "predictor"]
    rows = json.load(open(os.path.join(O, "label_free_transfer.json")))["rows"]
    qh = {(r["target"], r["split"]): r["q_label_free"] for r in rows}
    qh_mean = {g: float(np.exp(np.mean([np.log(r["q_label_free"]) for r in rows if r["target"] == g])))
               for g in {r["target"] for r in rows}}
    sc = scaled_errors()
    laws = {}
    y, rho, rhat, grp, kind, gpred = [], [], [], [], [], []
    for p in pairs:
        g = TL.base(p["target"])
        if g not in laws:
            laws[g] = TL.law(sc, g)
        q_hat = qh.get((g, p["split"]), qh_mean[g])
        y.append(p["coverage"])
        rho.append(p["ratio"])
        rhat.append(p["q_source"] / q_hat)
        grp.append(g)
        kind.append(p["kind"])
        gpred.append(p["predicted"])
    y, rho, rhat, grp, kind = map(np.array, (y, rho, rhat, grp, kind))
    G_check = np.array([laws[g](r)[0] for g, r in zip(grp, rho)])
    assert np.max(np.abs(G_check - np.array(gpred))) < 1e-6, "G does not reproduce the saved predictions"
    z = norm.ppf(0.95)
    out = {"n": int(len(y)), "n_groups": int(len(np.unique(grp))), "n_under80": int(np.sum(y < 80)),
           "ratio_error": {"median_factor": float(np.exp(np.median(np.abs(np.log(rhat / rho))))),
                           "p90_factor": float(np.exp(np.percentile(np.abs(np.log(rhat / rho)), 90))),
                           "mean_factor": float(np.exp(np.mean(np.abs(np.log(rhat / rho)))))},
           "median_by_kind": {k: {"n": int(np.sum(kind == k)), "median": float(np.median(y[kind == k])),
                                  "q25": float(np.percentile(y[kind == k], 25)),
                                  "q75": float(np.percentile(y[kind == k], 75)),
                                  "below80": 100 * float(np.mean(y[kind == k] < 80)),
                                  "above95": 100 * float(np.mean(y[kind == k] > 95))}
                              for k in np.unique(kind)}}
    for name, x in (("oracle", rho), ("realistic", rhat)):
        lx, ltrain = np.log(x), np.log(rho)
        pred = {"G": np.array([laws[g](v)[0] for g, v in zip(grp, x)]),
                "nominal": np.full(len(y), 90.0),
                "half_normal": 100 * (2 * norm.cdf(z * x) - 1),
                "laplace": 100 * (1 - 0.1 ** x)}
        lg, iso = np.zeros(len(y)), np.zeros(len(y))
        for g in np.unique(grp):
            tr = grp != g
            (a, b), _ = curve_fit(logistic, ltrain[tr], y[tr], p0=(1.0, 2.0), maxfev=20000)
            lg[~tr] = logistic(lx[~tr], a, b)
            ir = IsotonicRegression(y_min=0, y_max=100, increasing=True, out_of_bounds="clip").fit(ltrain[tr], y[tr])
            iso[~tr] = ir.predict(lx[~tr])
        pred["logistic_cv"], pred["isotonic_cv"] = lg, iso
        out[name] = {k: {**scores(y, v), "flag": flags(y, v, grp)} for k, v in pred.items()}
    # cluster bootstrap over target groups of the realistic G's MAE on unsaturated transfers
    rng = np.random.default_rng(0)
    gs = np.unique(grp)
    pg = out_pred = np.array([laws[g](v)[0] for g, v in zip(grp, rhat)])
    uns = (y > 1) & (y < 99)
    mae = []
    for _ in range(2000):
        pick = rng.choice(gs, len(gs))
        m = np.concatenate([np.flatnonzero((grp == g) & uns) for g in pick])
        mae.append(float(np.mean(np.abs(y[m] - pg[m]))))
    out["realistic"]["G"]["mae_unsat_ci"] = [float(np.percentile(mae, 2.5)), float(np.percentile(mae, 97.5))]
    del out_pred
    out["points"] = [{"kind": str(k), "group": str(g), "coverage": float(c), "rho": float(a), "rho_hat": float(b),
                      "pred_oracle": float(laws[g](a)[0]), "pred_realistic": float(laws[g](b)[0])}
                     for k, g, c, a, b in zip(kind, grp, y, rho, rhat)]
    xs = np.logspace(-2.5, 2.5, 200)
    out["curve"] = {"x": xs.tolist(), "G": [float(v) for v in TL.law(sc, None)(xs)]}
    return out


# ---------------------------------------------------------------- B. the margin as a prediction bound
def margin_bound():
    L = json.load(open(os.path.join(O, "label_free_law_frozen.json")))
    x, yq, g = np.log(L["noise"]), np.log(L["q90"]), L["groups"]
    K = len(x)

    def fit_pi(xi, yi, x0, level):
        b, a = np.polyfit(xi, yi, 1)
        res = yi - (a + b * xi)
        n = len(xi)
        s = np.sqrt(np.sum(res ** 2) / (n - 2))
        se = s * np.sqrt(1 + 1 / n + (x0 - xi.mean()) ** 2 / np.sum((xi - xi.mean()) ** 2))
        return a + b * x0, float(np.exp(student.ppf(level, n - 2) * se))

    loo = []
    for i in range(K):
        m = np.arange(K) != i
        pred, f90 = fit_pi(x[m], yq[m], x[i], 0.90)
        _, f95 = fit_pi(x[m], yq[m], x[i], 0.95)
        b, a = np.polyfit(x[m], yq[m], 1)
        # the frozen margin's construction inside the eight: largest leave-one-out factor among them
        inner = []
        for j in np.flatnonzero(m):
            mm = m.copy()
            mm[j] = False
            bj, aj = np.polyfit(x[mm], yq[mm], 1)
            inner.append(float(np.exp(yq[j] - (aj + bj * x[j]))))
        loo.append({"group": g[i], "factor": float(np.exp(yq[i] - pred)), "pi90": f90, "pi95": f95,
                    "max_loo_margin": max(inner)})
    out = {"K": K, "exceed_prob_max_of_K": 1 / (K + 1), "frozen_margin": L["guard_margin"], "loo": loo,
           "loo_exceed": {k: int(sum(r["factor"] > r[k] for r in loo)) for k in ("pi90", "pi95", "max_loo_margin")}}
    for name, f in (("HUST", "external_validation.json"), ("Tongji", "external_validation_tongji.json")):
        xv = json.load(open(os.path.join(O, f)))
        nu = float(np.mean([r["noise"] for r in xv["runs"]]))
        F = float(np.exp(np.mean([np.log(r["q_own"] / r["q_label_free"]) for r in xv["runs"]])))
        _, p90 = fit_pi(x, yq, np.log(nu), 0.90)
        _, p95 = fit_pi(x, yq, np.log(nu), 0.95)
        out[name] = {"F": F, "pi90": p90, "pi95": p95, "below_fitted_range": bool(np.log(nu) < x.min())}
    return out


# ---------------------------------------------------------------- C/D. other starts, intervals, cells
def starts_for(rv, labv, err, cells, first_norm, base, margin):
    groups = np.unique(labv)
    qg = np.array([fsq(rv[labv == gg]) for gg in groups])
    med = float(np.median(qg))
    mb = max(qg[i] / np.median(np.delete(qg, i)) for i in range(len(qg)))
    v = {"pooled": fsq(rv), "balanced": med, "balanced_margin": med * mb, "p75": float(np.percentile(qg, 75))}
    s0 = {k: {c: x for c in cells} for k, x in v.items()}
    s0["normalized"] = first_norm
    s0["protocol"] = {c: margin * base[c] for c in cells}
    return s0, float(mb)


def run_starts(err, own, cells, s0):
    res, hits = {}, {}
    for k, st in s0.items():
        for mode in ("fixed", "update"):
            q = ({c: np.full(len(err[c]), st[c]) for c in cells} if mode == "fixed"
                 else {c: R3.track(err[c], st[c], 0.1) for c in cells})
            res[f"{k}|{mode}"] = RB.evaluate(err, q, own)
            hits[f"{k}|{mode}"] = {c: (int(np.sum(err[c] <= q[c])), len(err[c])) for c in cells}
    return res, hits


def laboratory(df):
    per, hits = {}, {}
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
        qn = RB.normalized(rv, nvw, naw, floor)
        first_norm = R3.first_by_cell(qn, cell)
        s0, mb = starts_for(rv, labv, err, cells, first_norm, base, margin)
        res, h = run_starts(err, own, cells, s0)
        res["balanced_margin_factor"] = {"coverage": mb, "first": 0, "is_over_own": 1, "width_over_own": 1}
        for k, v in res.items():
            per.setdefault(d, {}).setdefault(k, []).append(v)
        for k, v in h.items():
            for c, hn in v.items():
                hits.setdefault(k, {}).setdefault(d, {}).setdefault(c, []).append(hn)
        print(f"[round5] {os.path.basename(f)}", flush=True)
    mbf = {d: float(np.mean([x["coverage"] for x in per[d].pop("balanced_margin_factor")])) for d in per}
    summ = R3.summarize(per)
    perd = {d: {k: RB.avg(v) for k, v in x.items()} for d, x in per.items()}
    return {"summary": summ, "per_dataset": perd, "balanced_margin_factor": mbf,
            "cells": {k: cell_stats(v) for k, v in hits.items() if k.endswith("|update") or k in ("protocol|fixed", "pooled|fixed")}}


def cell_stats(by_d):
    """by_d: {dataset: {cell: [(hits, n) per seed]}} -> bootstrap intervals and cell-level coverage."""
    rng = np.random.default_rng(0)
    per, boot = {}, []
    for d, cc in by_d.items():
        cs = list(cc)
        h = np.array([np.mean([x[0] for x in cc[c]]) for c in cs])
        n = np.array([np.mean([x[1] for x in cc[c]]) for c in cs])
        pick = rng.integers(0, len(cs), size=(N_BOOT, len(cs)))
        b = 100 * h[pick].sum(1) / n[pick].sum(1)
        boot.append(b)
        ok = n >= MINF
        cov_c = 100 * h[ok] / n[ok]
        per[d] = {"coverage": float(100 * h.sum() / n.sum()), "lo": float(np.percentile(b, 2.5)),
                  "hi": float(np.percentile(b, 97.5)), "n_cells": int(len(cs)),
                  "cell_weighted": float(np.mean(cov_c)), "cell_p5": float(np.percentile(cov_c, 5)),
                  "cell_min": float(np.min(cov_c)), "cells_below80": int(np.sum(cov_c < 80))}
    B = np.array(boot)
    return {"per_dataset": per,
            "mean": {"value": float(np.mean([v["coverage"] for v in per.values()])),
                     "lo": float(np.percentile(B.mean(0), 2.5)), "hi": float(np.percentile(B.mean(0), 97.5))},
            "min": {"value": float(np.min([v["coverage"] for v in per.values()])),
                    "lo": float(np.percentile(B.min(0), 2.5)), "hi": float(np.percentile(B.min(0), 97.5))},
            "cell_weighted_mean": float(np.mean([v["cell_weighted"] for v in per.values()])),
            "cell_min": float(np.min([v["cell_min"] for v in per.values()])),
            "cells_below80": int(sum(v["cells_below80"] for v in per.values()))}


def external(pred_file, result_file, V):
    P = dict(np.load(os.path.join(O, pred_file), allow_pickle=True))
    x0 = json.load(open(os.path.join(O, result_file)))["runs"][0]
    law = json.load(open(os.path.join(O, "label_free_law_frozen.json")))
    cells = np.unique(P["cell"])
    test0 = np.random.default_rng(0).permutation(cells)[len(cells) // 2:]
    k = np.isin(P["cell"], test0)
    order = np.lexsort((P["cycle"][k], P["cell"][k]))
    y, pred, X, cell = (P[n][k][order] for n in ("y", "pred", "x", "cell"))
    r = np.abs(y.astype(float) - pred.astype(float))
    cs = list(dict.fromkeys(cell))
    err = RB.by_cell(r, cell, cs)
    own = {c: np.full(len(err[c]), x0["q_own"]) for c in cs}
    a, b, margin = law["intercept"], law["slope"], law["guard_margin"]
    naw = R3.rough(X.astype(float))
    first = R3.first_by_cell(naw, cell)
    base = {c: float(np.exp(a + b * np.log(max(first[c], 1e-9)))) for c in cs}
    floor = float(np.quantile(V["nu"][V["nu"] > 0], 0.01))
    first_norm = R3.first_by_cell(RB.normalized(V["r"], V["nu"], naw, floor), cell)
    s0, mb = starts_for(V["r"], V["lab"], err, cs, first_norm, base, margin)
    res, h = run_starts(err, own, cs, s0)
    rng = np.random.default_rng(0)
    pick = rng.integers(0, len(cs), size=(N_BOOT, len(cs)))
    for kk, v in h.items():
        hh = np.array([v[c][0] for c in cs])
        nn = np.array([v[c][1] for c in cs])
        bb = 100 * hh[pick].sum(1) / nn[pick].sum(1)
        res[kk]["lo"], res[kk]["hi"] = float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))
    res["balanced_margin_factor"] = float(mb)
    return res


# ---------------------------------------------------------------- E. decisions: cost sweep
def decision_sweep():
    D = json.load(open(os.path.join(O, "decision_consequences.json")))
    ratios = np.logspace(-1, 2, 61)
    out = {"ratios": ratios.tolist()}
    for t, v in D["laboratory"].items():
        meth = [m for m in v if isinstance(v[m], dict)]
        cost = {m: [float(r * v[m]["late_cells"] + v[m]["early_life_lost"]) for r in ratios] for m in meth}
        best = [min(meth, key=lambda m: cost[m][i]) for i in range(len(ratios))]
        p, o = v["noise_track"], v["pooled_track"]
        den = o["late_cells"] - p["late_cells"]
        out[t] = {"cost": cost, "best": best,
                  "break_even_protocol_vs_pooled_update": (float((p["early_life_lost"] - o["early_life_lost"]) / den)
                                                          if den > 0 else None),
                  "late": {m: v[m]["late_cells"] for m in meth}, "lost": {m: v[m]["early_life_lost"] for m in meth}}
    return out


def main():
    df = pd.read_pickle(os.path.join(C, "soh_table.pkl"))
    out = {"diagnostic": diagnostic(), "margin": margin_bound(), "decisions": decision_sweep()}
    print(json.dumps({k: out["diagnostic"][k] for k in ("ratio_error", "median_by_kind")}, indent=0))
    for nm in ("oracle", "realistic"):
        print(nm, {k: (round(v["mae_unsat"], 1), round(v["within10_unsat"]), round(v["r2_all"], 2),
                       v["flag"]["fixed80"], v["flag"]["cv_youden"]) for k, v in out["diagnostic"][nm].items()})
    print("margin", {k: v for k, v in out["margin"].items() if k != "loo"})
    V = R3.lab_validation_x()
    out["external"] = {"HUST": external("external_hust_predictions.npz", "external_validation.json", V),
                       "Tongji": external("external_tongji_predictions.npz", "external_validation_tongji.json", V)}
    for n, e in out["external"].items():
        print(n, {k: (round(v["coverage"], 1), round(v["is_over_own"], 2)) for k, v in e.items() if isinstance(v, dict)})
    out["laboratory"] = laboratory(df)
    for k, v in out["laboratory"]["summary"].items():
        print("lab", k, {a: round(b, 2) for a, b in v.items()})
    for k, v in out["laboratory"]["cells"].items():
        print("cells", k, v["mean"], v["min"], v["cell_weighted_mean"], v["cell_min"], v["cells_below80"])
    with open(os.path.join(O, "review_round5.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    import sys
    if "--diagnostic-only" in sys.argv:  # refresh part A in place, the other parts unchanged
        P = os.path.join(O, "review_round5.json")
        out = json.load(open(P))
        out["diagnostic"] = diagnostic()
        with open(P, "w") as fh:
            json.dump(out, fh, indent=1)
    else:
        main()
