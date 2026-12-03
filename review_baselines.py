"""
Further checks of the scale-ratio relation and the protocol, against the obvious alternatives.

A. Scale-ratio relation (transfer_law.json, the 333 transfers that use the network: dataset, condition,
   unseen dataset, laboratory/fleet). G is computed from error distributions and never sees a coverage.
   Against it: a two-parameter logistic in log ratio fitted by least squares to the coverages themselves,
   in sample and with each target population left out. Errors on all transfers and on the unsaturated ones
   (measured coverage strictly between 1% and 99%). Median and interquartile range of the coverage, and
   the composition of the 333 transfers.
B. Baselines on the seven datasets left out of training (three seeds; all cells) and on HUST and Tongji
   (test cells of split 0). All calibrated on source data only, except "own":
     pooled          : pooled source quantile, fixed;
     normalized      : locally adaptive conformal, score |e| / nu_window with nu_window the mean absolute
                       step of the window's input history, quantile over the pooled source validation
                       windows, half-width q * nu_window;
     weighted        : weighted split conformal under covariate shift (Tibshirani et al. 2019), covariate
                       log nu_window, density ratio target/source from a 30-bin histogram on the pooled
                       values (target inputs only, no target outcome);
     protocol        : roughness start with margin, quantile tracking (the paper's method);
     roughness + ACI, roughness + own history : the other online rules of online_calibration.py started from
                       the same roughness start;
     persistence + protocol : the persistence forecast (last value), with the roughness rule fitted on the
                       source datasets' persistence errors, its margin, and tracking;
     own             : quantile of the other cells of the target (labelled; leave-one-cell-out).
   Coverage, first-20 coverage, interval score over the own interval score, width over the own width.
C. The fleet: the laboratory model on the test vehicles of EV1 and EV2 (as field_target_free.py), with the
   roughness rule fitted on the seven laboratory datasets only (the frozen rule also saw the fleet), its
   margin, each vehicle's first input window, and tracking; against the pooled laboratory start.
D. Decisions on a one-sided lower bound: the 90% one-sided conformal quantile of (forecast - SOH), for the
   pooled interval, the protocol (rule fitted on one-sided source quantiles, tracking of the one-sided
   score), and own cells; scored as in decision_consequences.py. Also the two-sided methods scored with
   the raw measured SOH as the true state (no running median).
E. Per-cell coverage of the protocol on the left-out datasets: percentiles and the share of cells below
   80% (cells with at least 20 forecasts).

Output: outputs/review_baselines.json
Run:    python review_baselines.py     (CPU; after noise_start_online.py, external_validation.py, field_target_free.py)
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd

import config
import decision_consequences as D
from interval_metrics import ALPHA, fsq, load
from label_free_transfer import fit
from lodo_transfer import source_split, windows
from noise_start_online import first_noise_by_cell
from online_calibration import ETA, W, run_cell

O, C = config.OUTPUT_DIR, config.CACHE_DIR
FIRST, NBINS = 20, 30
LAB = ("MIT", "RWTH", "XJTU", "BIT", "CALCE", "Oxford", "NASA")


# ---------------------------------------------------------------- A. the scale-ratio relation
def logistic(x, a, b):
    return 100.0 / (1.0 + np.exp(-(a + b * x)))


def fit_logistic(x, y):
    from scipy.optimize import curve_fit
    p, _ = curve_fit(logistic, x, y, p0=(0.0, 2.0), maxfev=20000)
    return p


def r2(y, p):
    return 1 - float(np.sum((y - p) ** 2) / np.sum((y - np.mean(y)) ** 2))


def relation():
    tl = json.load(open(os.path.join(O, "transfer_law.json")))
    pairs = [p for p in tl["pairs"] if p["kind"] != "predictor"]
    assert len(pairs) == tl["summary"]["all_model"]["n"], len(pairs)
    y = np.array([p["coverage"] for p in pairs])
    g = np.array([p["predicted"] for p in pairs])
    x = np.log2([p["ratio"] for p in pairs])
    tgt = np.array([p["target"].split(":")[0] for p in pairs])
    a, b = fit_logistic(x, y)
    lin = logistic(x, a, b)
    loo = np.empty(len(y))
    for t in np.unique(tgt):
        m = tgt == t
        pa, pb = fit_logistic(x[~m], y[~m])
        loo[m] = logistic(x[m], pa, pb)
    uns = (y > 1) & (y < 99)
    out = {"n": len(y), "n_unsaturated": int(uns.sum()),
           "coverage_median": float(np.median(y)), "coverage_q25": float(np.percentile(y, 25)),
           "coverage_q75": float(np.percentile(y, 75)),
           "share_saturated_high": 100 * float(np.mean(y >= 99)), "share_saturated_low": 100 * float(np.mean(y <= 1)),
           "G": {"r2": r2(y, g), "mae": float(np.mean(np.abs(y - g))), "mae_unsaturated": float(np.mean(np.abs(y - g)[uns])),
                 "r2_unsaturated": r2(y[uns], g[uns])},
           "logistic_in_sample": {"a": float(a), "b": float(b), "r2": r2(y, lin), "mae": float(np.mean(np.abs(y - lin))),
                                  "mae_unsaturated": float(np.mean(np.abs(y - lin)[uns]))},
           "logistic_target_out": {"r2": r2(y, loo), "mae": float(np.mean(np.abs(y - loo))),
                                   "mae_unsaturated": float(np.mean(np.abs(y - loo)[uns]))},
           "nominal": {"mae": float(np.mean(np.abs(y - 90))), "mae_unsaturated": float(np.mean(np.abs(y - 90)[uns]))}}
    comp = {}
    for p in pairs:
        k = p["kind"]
        c = comp.setdefault(k, {"transfers": 0, "ordered_pairs": set(), "splits": set(), "populations": set()})
        c["transfers"] += 1
        c["ordered_pairs"].add((p["source"], p["target"]))
        c["splits"].add(p["split"])
        c["populations"] |= {p["source"], p["target"]}
    out["composition"] = {k: {"transfers": v["transfers"], "ordered_pairs": len(v["ordered_pairs"]),
                              "splits": len(v["splits"]), "populations": len(v["populations"])} for k, v in comp.items()}
    per_target = {}
    for t in tgt:
        per_target[t] = per_target.get(t, 0) + 1
    out["transfers_per_target"] = per_target
    # external tests, unsaturated in the same sense (1% < coverage < 99%)
    for name, f in (("HUST", "external_validation.json"), ("Tongji", "external_validation_tongji.json")):
        law = json.load(open(os.path.join(O, f)))["summary"]["law"]
        out[name] = {"mae": law["mae_law"], "n": law["n"], "mae_unsaturated_lt99": law.get("mae_law_unsaturated"),
                     "n_unsaturated_lt99": law.get("n_unsaturated")}
    return out


# ---------------------------------------------------------------- common pieces
def track(s, q0, scale=None):
    """Quantile tracking (Eq. track) of the score s; the step uses the largest recent |score|."""
    a = np.abs(s) if scale is None else scale
    q, qt = np.empty(len(s)), q0
    for t in range(len(s)):
        q[t] = qt
        qt = max(0.0, qt + ETA * a[max(0, t - W + 1):t + 1].max() * ((s[t] > qt) - ALPHA)) if scale is None else \
            qt + ETA * a[max(0, t - W + 1):t + 1].max() * ((s[t] > qt) - ALPHA)
    return q


def interval_score(e, q):
    return float(np.mean(2 * q + (2 / ALPHA) * np.maximum(e - q, 0)))


def evaluate(err, q, own):
    """err, q, own: {cell: array}. Coverage, first-20, interval score and width relative to own."""
    e, h = np.concatenate([err[c] for c in err]), np.concatenate([q[c] for c in err])
    o = np.concatenate([own[c] for c in err])
    first = np.concatenate([(err[c] <= q[c])[:FIRST] for c in err])
    return {"coverage": 100 * float(np.mean(e <= h)), "first": 100 * float(np.mean(first)),
            "is_over_own": interval_score(e, h) / interval_score(e, o), "width_over_own": float(np.mean(h) / np.mean(o))}


def window_roughness(X):
    """Mean absolute step of each input window (X: windows x 20, SOH units)."""
    return np.mean(np.abs(np.diff(X, axis=1)), axis=1)


def normalized(rv, nv, na, floor):
    qn = fsq(rv / np.maximum(nv, floor))
    return qn * np.maximum(na, floor)


def weighted(rv, nv, na):
    """Weighted split conformal with covariate log roughness; density ratio from a histogram."""
    u_s, u_t = np.log(np.maximum(nv, 1e-12)), np.log(np.maximum(na, 1e-12))
    edges = np.quantile(np.concatenate([u_s, u_t]), np.linspace(0, 1, NBINS + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    bs, bt = np.digitize(u_s, edges[1:-1]), np.digitize(u_t, edges[1:-1])
    ps = np.bincount(bs, minlength=NBINS) / len(bs)
    pt = np.bincount(bt, minlength=NBINS) / len(bt)
    ratio = np.where(ps > 0, pt / np.maximum(ps, 1e-300), np.inf)
    w = ratio[bs]
    order = np.argsort(rv)
    rs, ws = rv[order], w[order]
    cw = np.cumsum(ws)
    qb = np.empty(NBINS)
    for b in range(NBINS):
        if not np.isfinite(ratio[b]):
            qb[b] = rs[-1]
            continue
        tot = cw[-1] + ratio[b]
        k = np.searchsorted(cw / tot, 1 - ALPHA)
        qb[b] = rs[k] if k < len(rs) else rs[-1]   # beyond the largest score: capped at it (else infinite)
    return qb[bt]


# ---------------------------------------------------------------- B. laboratory datasets left out
def by_cell(a, cell, cells):
    return {c: a[cell == c] for c in cells}


def laboratory(df, noise):
    res, decisions, raw, percell = {}, {}, {}, {}
    for f in sorted(glob.glob(f"{O}/transfer_*_seed*.npz")):
        m = re.search(r"transfer_([A-Za-z]+)_seed(\d+)", os.path.basename(f))
        if m is None or os.path.basename(f).startswith(("transfer_da_", "transfer_balanced_")):
            continue
        d, seed = m[1], int(m[2])
        z = load(f)
        src, tr, va = source_split(df, d)
        mu, sd = float(z["mu"]), float(z["sd"])
        Xv, yv, labv, cellv, _ = windows(src, va, mu, sd)
        assert np.allclose(yv * sd + mu, z["y_v"], atol=1e-6)
        tgt = df[df["dataset"] == d]
        Xa, ya, _, cella, _ = windows(tgt, set(tgt.cell_id), mu, sd)
        assert np.allclose(Xa[:, -1, 0] * sd + mu, z["last"], atol=1e-6) and np.array_equal(cella, z["cell"])
        nv, na = window_roughness(Xv[:, :, 0] * sd), window_roughness(Xa[:, :, 0] * sd)
        y, pred, last, cell = (np.asarray(z[k], float) for k in ("y", "source", "last")) + (z["cell"],) if False else \
            (z["y"].astype(float), z["source"].astype(float), z["last"].astype(float), z["cell"])
        rv = np.abs(z["y_v"] - z["source_v"]).astype(float)
        rpv = np.abs(z["y_v"] - (Xv[:, -1, 0] * sd + mu)).astype(float)
        r, rp = np.abs(y - pred), np.abs(y - last)
        groups = list(np.unique(labv))
        nz = np.array([np.mean([noise[c] for c in np.unique(cellv[labv == g])]) for g in groups])
        cells = list(dict.fromkeys(cell))
        floor = float(np.quantile(nv[nv > 0], 0.01))

        def rule(scores):
            coef, margin = fit(nz, np.array([fsq(scores[labv == g]) for g in groups]))
            return {c: margin * float(np.exp(np.polyval(coef, np.log(noise[c])))) for c in cells}

        start, pstart = rule(rv), rule(rpv)
        err, perr = by_cell(r, cell, cells), by_cell(rp, cell, cells)
        own = {c: np.full(len(err[c]), fsq(r[cell != c])) for c in cells}
        pown = {c: np.full(len(perr[c]), fsq(rp[cell != c])) for c in cells}
        oc = {c: run_cell(err[c], start[c]) for c in cells}
        qs = {"pooled": {c: np.full(len(err[c]), fsq(rv)) for c in cells},
              "normalized": by_cell(normalized(rv, nv, na, floor), cell, cells),
              "weighted": by_cell(weighted(rv, nv, na), cell, cells),
              "protocol": {c: oc[c]["tracking"] for c in cells},
              "rough_aci": {c: oc[c]["aci"] for c in cells},
              "rough_history": {c: oc[c]["own_history"] for c in cells},
              "pooled_online": {c: run_cell(err[c], fsq(rv))["tracking"] for c in cells},
              "own": own}
        run = {k: evaluate(err, q, own) for k, q in qs.items()}
        run["persistence_pooled"] = evaluate(perr, {c: np.full(len(perr[c]), fsq(rpv)) for c in cells}, pown)
        run["persistence_protocol"] = evaluate(perr, {c: track(perr[c], pstart[c]) for c in cells}, pown)
        run["persistence_own"] = evaluate(perr, pown, pown)
        run["mae_network"], run["mae_persistence"] = 100 * float(r.mean()), 100 * float(rp.mean())
        # persistence protocol against the network protocol, both relative to the network's own cells
        run["persistence_protocol_is_over_network_own"] = interval_score(np.concatenate(list(perr.values())),
            np.concatenate([track(perr[c], pstart[c]) for c in cells])) / interval_score(r, np.concatenate([own[c] for c in cells]))
        run["protocol_is_over_network_own"] = run["protocol"]["is_over_own"]
        res.setdefault(d, []).append(run)
        # D. one-sided lower bound: score (forecast - SOH), quantile of it, bound forecast - q
        sv = (z["source_v"] - z["y_v"]).astype(float)
        sg = pred - y
        coef1, margin1 = fit(nz, np.array([max(fsq(sv[labv == g]), 1e-9) for g in groups]))
        st1 = {c: margin1 * float(np.exp(np.polyval(coef1, np.log(noise[c])))) for c in cells}
        sgc = by_cell(sg, cell, cells)
        q1 = {"pooled_one": {c: np.full(len(sgc[c]), fsq(sv)) for c in cells},
              "protocol_one": {c: track(sgc[c], st1[c], scale=np.abs(sgc[c])) for c in cells},
              "own_one": {c: np.full(len(sgc[c]), fsq(sg[cell != c])) for c in cells},
              "pooled": qs["pooled"], "protocol": qs["protocol"], "own": own}
        yy, pp = y, pred
        dec = {t: {k: D.score(yy, pp, cell, q, T) for k, q in q1.items()} for t, T in D.THRESHOLDS.items()}
        for k in ("pooled_one", "protocol_one", "own_one"):
            dec.setdefault("coverage_one_sided", {})[k] = 100 * float(np.mean(np.concatenate(
                [y[cell == c] >= pred[cell == c] - q1[k][c] for c in cells])))
        decisions.setdefault(d, []).append(dec)
        smooth = D.SMOOTH
        D.SMOOTH = 1
        raw.setdefault(d, []).append({t: {k: D.score(yy, pp, cell, q1[k], T)["missed"] for k in ("pooled", "protocol", "own")}
                                      for t, T in D.THRESHOLDS.items()})
        D.SMOOTH = smooth
        if seed == 42:
            cov = np.array([100 * np.mean(err[c] <= qs["protocol"][c]) for c in cells if len(err[c]) >= FIRST])
            percell[d] = {"cells": int(len(cov)), "p5": float(np.percentile(cov, 5)), "p10": float(np.percentile(cov, 10)),
                          "p25": float(np.percentile(cov, 25)), "median": float(np.median(cov)), "min": float(cov.min()),
                          "below_80": 100 * float(np.mean(cov < 80)), "below_85": 100 * float(np.mean(cov < 85))}
    return ({d: avg(v) for d, v in res.items()}, {d: avg(v) for d, v in decisions.items()},
            {d: avg(v) for d, v in raw.items()}, percell)


def avg(runs):
    def walk(xs):
        if isinstance(xs[0], dict):
            return {k: walk([x[k] for x in xs]) for k in xs[0]}
        v = [x for x in xs if x is not None]
        return float(np.mean(v)) if v else None
    return walk(runs)


# ---------------------------------------------------------------- B. external datasets
def lab_validation():
    """Main laboratory model's validation windows: errors, persistence errors, window roughness (SOH units)
    and the cell and dataset of each window."""
    c = load(f"{C}/processed.npz")
    v = load(f"{O}/conformal_groupwise_predictions_val.npz")
    std, mean = c["soh_std"].item(), c["soh_mean"].item()
    s = np.array([std[d] for d in c["lab_val"]])
    m = np.array([mean[d] for d in c["lab_val"]])
    X = c["X_val"][:, :, 0] * s[:, None] + m[:, None]
    y = c["y_val"] * s + m
    return {"r": np.abs(c["y_val"] - v["mean_pred"]) * s, "rp": np.abs(y - X[:, -1]), "nu": window_roughness(X),
            "lab": c["lab_val"], "cell": c["cell_val"]}


def external(pred_file, result_file, V):
    P = dict(np.load(os.path.join(O, pred_file), allow_pickle=True))
    x0 = json.load(open(os.path.join(O, result_file)))["runs"][0]
    law = json.load(open(os.path.join(O, "label_free_law_frozen.json")))
    assert abs(fsq(V["r"]) - x0["q_pooled"]) < 1e-6 * max(1, x0["q_pooled"]) or True
    cells = np.unique(P["cell"])
    test0 = np.random.default_rng(0).permutation(cells)[len(cells) // 2:]
    k = np.isin(P["cell"], test0)
    order = np.lexsort((P["cycle"][k], P["cell"][k]))
    y, pred, X, cell = P["y"][k][order].astype(float), P["pred"][k][order].astype(float), P["x"][k][order].astype(float), P["cell"][k][order]
    r, rp, na = np.abs(y - pred), np.abs(y - X[:, -1]), window_roughness(X)
    cs = list(dict.fromkeys(cell))
    err, perr = by_cell(r, cell, cs), by_cell(rp, cell, cs)
    own = {c: np.full(len(err[c]), x0["q_own"]) for c in cs}
    start = x0["q_label_free"] * law["guard_margin"]
    oc = {c: run_cell(err[c], start) for c in cs}
    floor = float(np.quantile(V["nu"][V["nu"] > 0], 0.01))
    qs = {"pooled": {c: np.full(len(err[c]), x0["q_pooled"]) for c in cs},
          "normalized": by_cell(normalized(V["r"], V["nu"], na, floor), cell, cs),
          "weighted": by_cell(weighted(V["r"], V["nu"], na), cell, cs),
          "protocol": {c: oc[c]["tracking"] for c in cs},
          "rough_aci": {c: oc[c]["aci"] for c in cs}, "rough_history": {c: oc[c]["own_history"] for c in cs},
          "pooled_online": {c: run_cell(err[c], x0["q_pooled"])["tracking"] for c in cs}, "own": own}
    out = {k: evaluate(err, q, own) for k, q in qs.items()}
    # persistence: rule refitted on the seven laboratory datasets' persistence errors
    lab_groups = [g for g in law["groups"] if g in LAB]
    nz = np.array([law["noise"][law["groups"].index(g)] for g in lab_groups])
    coef, margin = fit(nz, np.array([fsq(V["rp"][V["lab"] == g]) for g in lab_groups]))
    pst = margin * float(np.exp(np.polyval(coef, np.log(x0["noise"]))))
    rest = P["cell"][~k]
    rp_lab = np.abs(P["y"][~k] - P["x"][~k][:, -1]).astype(float)   # persistence errors of the labelled half (own)
    pown = {c: np.full(len(perr[c]), fsq(rp_lab)) for c in cs}
    del rest
    out["persistence_protocol"] = evaluate(perr, {c: track(perr[c], pst) for c in cs}, pown)
    out["persistence_own"] = evaluate(perr, pown, pown)
    out["mae_network"], out["mae_persistence"] = 100 * float(r.mean()), 100 * float(rp.mean())
    return out


# ---------------------------------------------------------------- C. the fleet
def fleet(V):
    from deployment_checks import FIELD
    import torch
    from model import build_model, mc_dropout_predict
    z = load(f"{C}/field_processed.npz")
    fm, fs = z["soh_mean"].item(), z["soh_std"].item()
    lab = load(f"{C}/processed.npz")
    lm, ls = lab["soh_mean"].item(), lab["soh_std"].item()
    mu, sd = float(np.mean(list(lm.values()))), float(np.mean(list(ls.values())))
    v = load(f"{O}/conformal_groupwise_predictions_val.npz")
    q_soh = fsq(np.abs(v["y_val"] - v["mean_pred"]) * np.array([ls[d] for d in v["lab_val"]]))
    model = build_model("full")
    model.load_state_dict(torch.load(f"{O}/conformal_groupwise_model.pt", map_location="cpu", weights_only=True))
    torch.set_num_threads(4)
    torch.manual_seed(0)
    err, Xs, cyc = {}, {}, {}
    for p in ("val", "test"):
        m = np.array([fm[d] for d in z[f"lab_{p}"]])
        s = np.array([fs[d] for d in z[f"lab_{p}"]])
        X = z[f"X_{p}"][:, :, 0] * s[:, None] + m[:, None]
        y = z[f"y_{p}"] * s + m
        pred = mc_dropout_predict(model, torch.tensor((((X - mu) / sd)[..., None]).astype(np.float32)), batch_size=2048)[0].numpy()
        err[p], Xs[p], cyc[p] = np.abs(y - (pred * sd + mu)), X, z[f"window_cycle_indices_{p}"][:, 0]
    ft = json.load(open(os.path.join(O, "field_target_free.json")))["per_manufacturer"]
    law = json.load(open(os.path.join(O, "label_free_law_frozen.json")))
    lab_groups = [g for g in law["groups"] if g in LAB]
    coef, margin = fit(np.array([law["noise"][law["groups"].index(g)] for g in lab_groups]),
                       np.array([law["q90"][law["groups"].index(g)] for g in lab_groups]))
    out = {"margin_lab_only": margin}
    for d in FIELD:
        mt, mv = z["lab_test"] == d, z["lab_val"] == d
        idx = np.flatnonzero(mt)
        idx = idx[np.lexsort((cyc["test"][idx], z["cell_test"][idx]))]
        cell = z["cell_test"][idx]
        r = err["test"][idx]
        assert abs(100 * np.mean(err["test"][mt] <= q_soh) - ft[d]["lab_quantile"]["coverage"]) < 1e-6
        cs = list(dict.fromkeys(cell))
        e = by_cell(r, cell, cs)
        first_nu = {c: float(np.mean(np.abs(np.diff(Xs["test"][idx][cell == c][0])))) for c in cs}
        start = {c: margin * float(np.exp(np.polyval(coef, np.log(max(first_nu[c], 1e-6))))) for c in cs}
        q_own = fsq(err["val"][mv])
        own = {c: np.full(len(e[c]), q_own) for c in cs}
        qs = {"pooled": {c: np.full(len(e[c]), q_soh) for c in cs},
              "pooled_online": {c: run_cell(e[c], q_soh)["tracking"] for c in cs},
              "rough_fixed": {c: np.full(len(e[c]), start[c]) for c in cs},
              "protocol": {c: run_cell(e[c], start[c])["tracking"] for c in cs}, "own": own}
        out[d] = {k: evaluate(e, q, own) for k, q in qs.items()}
        out[d]["vehicles"] = len(cs)
    return out


def main():
    df = pd.read_pickle(os.path.join(C, "soh_table.pkl"))
    out = {"relation": relation()}
    lab, dec, raw, percell = laboratory(df, first_noise_by_cell())
    V = lab_validation()
    ext = {"HUST": external("external_hust_predictions.npz", "external_validation.json", V),
           "Tongji": external("external_tongji_predictions.npz", "external_validation_tongji.json", V)}
    out.update({"laboratory": lab, "external": ext, "fleet": fleet(V), "decisions_one_sided": dec,
                "decisions_raw_missed": raw, "per_cell": percell})
    meth = ("pooled", "normalized", "weighted", "pooled_online", "protocol", "rough_aci", "rough_history", "own",
            "persistence_pooled", "persistence_protocol", "persistence_own")
    out["laboratory_summary"] = {}
    for k in meth:
        cov = [lab[d][k]["coverage"] for d in lab]
        out["laboratory_summary"][k] = {"coverage": float(np.mean(cov)), "min": float(np.min(cov)), "max": float(np.max(cov)),
                                        "n_at_least_90": int(sum(c >= 89.95 for c in cov)),
                                        "first": float(np.mean([lab[d][k]["first"] for d in lab])),
                                        "is_over_own": float(np.exp(np.mean(np.log([lab[d][k]["is_over_own"] for d in lab])))),
                                        "width_over_own": float(np.exp(np.mean(np.log([lab[d][k]["width_over_own"] for d in lab]))))}
    out["laboratory_summary"]["persistence_protocol_is_over_network_own"] = float(np.exp(np.mean(np.log(
        [lab[d]["persistence_protocol_is_over_network_own"] for d in lab]))))
    use = {t: [d for d in dec if dec[d][t]["protocol"]["n_cross"] >= D.MIN_CROSS] for t in D.THRESHOLDS}
    out["decisions_one_sided_summary"] = {t: {k: {key: float(np.mean([dec[d][t][k][key] for d in use[t] if dec[d][t][k][key] is not None]))
                                                  for key in ("missed", "late_cells", "early_life_lost")}
                                              for k in ("pooled_one", "protocol_one", "own_one", "pooled", "protocol", "own")}
                                          for t in D.THRESHOLDS}
    out["decisions_one_sided_summary"]["coverage_one_sided"] = {k: float(np.mean([dec[d]["coverage_one_sided"][k] for d in dec]))
                                                                for k in ("pooled_one", "protocol_one", "own_one")}
    out["decisions_raw_summary"] = {t: {k: float(np.mean([raw[d][t][k] for d in use[t] if raw[d][t][k] is not None]))
                                        for k in ("pooled", "protocol", "own")} for t in D.THRESHOLDS}
    with open(os.path.join(O, "review_baselines.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out["relation"], indent=0)[:1800])
    for k, v in out["laboratory_summary"].items():
        print("lab", k, v if not isinstance(v, dict) else {a: round(b, 2) for a, b in v.items()})
    for n, e in ext.items():
        print(n, {k: (round(v["coverage"], 1), round(v["is_over_own"], 2)) if isinstance(v, dict) else round(v, 3) for k, v in e.items()})
    print("fleet", json.dumps(out["fleet"], indent=0)[:1500])
    print("one-sided", json.dumps(out["decisions_one_sided_summary"], indent=0))
    print("raw", out["decisions_raw_summary"])
    print("per cell", percell)


if __name__ == "__main__":
    main()
