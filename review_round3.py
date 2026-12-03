"""
Third review round: what each part of the protocol contributes, the coverage-width frontier, a roughness
that excludes the most recent steps, the practical accuracy of the scale-ratio relation, and confidence
intervals for the fleet.

A. Accuracy of the relation (transfer_law.json, 333 transfers, G with the target left out): on the
   unsaturated transfers (1% < coverage < 99%), the share predicted within 5 and 10 points and the
   percentiles of the absolute error; as a diagnostic, how well G separates transfers that under-cover by
   more than 10 points (coverage < 80%) from the rest. The pairs are saved for the predicted-against-observed
   plot.
B. Ablation on the seven datasets left out of training (three seeds, all cells) and on HUST and Tongji (test
   cells of split 0). Each step adds one part, so the contribution of each is visible:
     normalized, exponent 1   : score |e| / nu_window, pooled source quantile (locally adaptive conformal);
     normalized, fitted exponent : score |e| / nu_window^b, b the slope of the roughness rule;
     population rule          : q = exp(a + b log nu_pop), nu_pop the mean first-window roughness of the
                                target's cells (inputs only), no margin, no update (aggregation);
     cell rule                : the same at each cell's first-window roughness, no margin, no update;
     + margin                 : the cell rule times the margin, fixed (the guarded start);
     + update, no margin      : the cell rule without margin, updated online;
     + margin + update        : the protocol.
   The rule (a, b) and the margin are fitted on the source datasets (laboratory) or are the frozen rule
   (external), as in the paper.
C. Frontier on the laboratory datasets: start (1, 1.5, 2, 3 times the cell rule, or the margin) times
   step (fixed, eta = 0.05, 0.1, 0.2, 0.4), and ACI and own-history from the margin start; coverage, worst
   dataset, datasets at 90%, and interval score over own cells (geometric mean over datasets).
D. Roughness that excludes the most recent steps: nu' (the first 18 of the window's 19 steps, i.e. without
   the step into the last input value) and nu'' (the first 10 steps only). For each: the rule and margin
   refitted with it on the source datasets, the guarded start (fixed) and the protocol; and the Spearman
   correlation, over the seven laboratory datasets and the two fleet manufacturers, between the own 90%
   quantile and the mean first-window roughness of each version.
E. The fleet: 95% vehicle-bootstrap intervals of coverage and first-20 coverage of the protocol, the online
   update from the pooled start, the fixed guarded start and the pooled quantile (review_baselines.fleet).

Output: outputs/review_round3.json
Run:    python review_round3.py      (CPU; after review_baselines.py)
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config
import review_baselines as RB
from interval_metrics import ALPHA, fsq, load
from label_free_transfer import fit
from lodo_transfer import source_split, windows
from online_calibration import W, run_cell

O, C = config.OUTPUT_DIR, config.CACHE_DIR
FIRST, N_BOOT = 20, config.N_BOOT
LAB = RB.LAB
STARTS = ("1.0", "1.5", "2.0", "3.0", "margin")
ETAS = ("fixed", "0.05", "0.1", "0.2", "0.4")
VARIANTS = {"nu": slice(0, 19), "nu_excl_last": slice(0, 18), "nu_first_half": slice(0, 10)}
LADDER = ("normalized", "normalized_fitted", "population_rule", "cell_rule", "cell_rule_margin",
          "cell_rule_update", "protocol")


def rough(X, part=slice(0, 19)):
    """Mean absolute step over the chosen steps of each window (X: windows x 20, SOH units)."""
    return np.mean(np.abs(np.diff(X, axis=1))[:, part], axis=1)


def track(s, q0, eta):
    q, qt = np.empty(len(s)), q0
    for t in range(len(s)):
        q[t] = qt
        qt = max(0.0, qt + eta * s[max(0, t - W + 1):t + 1].max() * ((s[t] > qt) - ALPHA))
    return q


def first_by_cell(v, cell):
    """Value at each cell's first window (windows are in time order within a cell)."""
    out = {}
    for i, c in enumerate(cell):
        out.setdefault(c, v[i])
    return out


# ---------------------------------------------------------------- A. accuracy of the relation
def relation_accuracy():
    tl = json.load(open(os.path.join(O, "transfer_law.json")))
    pairs = [p for p in tl["pairs"] if p["kind"] != "predictor"]
    y = np.array([p["coverage"] for p in pairs])
    g = np.array([p["predicted"] for p in pairs])
    a = np.abs(y - g)
    uns = (y > 1) & (y < 99)
    au = a[uns]
    under, flag = y < 80, g < 80
    out = {"n": int(len(y)), "n_unsaturated": int(uns.sum()),
           "within5_unsat": 100 * float(np.mean(au <= 5)), "within10_unsat": 100 * float(np.mean(au <= 10)),
           "within5_all": 100 * float(np.mean(a <= 5)), "within10_all": 100 * float(np.mean(a <= 10)),
           "abs_err_unsat_p50": float(np.median(au)), "abs_err_unsat_p90": float(np.percentile(au, 90)),
           "nominal_within10_unsat": 100 * float(np.mean(np.abs(y[uns] - 90) <= 10)),
           "under80": {"n": int(under.sum()), "flagged": int((under & flag).sum()),
                       "sensitivity": 100 * float(np.mean(flag[under])), "specificity": 100 * float(np.mean(~flag[~under])),
                       "false_alarm": int((flag & ~under).sum())},
           "bands": {}}
    for lo, hi in ((0, 50), (50, 80), (80, 95), (95, 101)):
        m = (g >= lo) & (g < hi)
        if m.any():
            out["bands"][f"{lo}-{min(hi, 100)}"] = {"n": int(m.sum()), "observed_median": float(np.median(y[m])),
                                                    "observed_p10": float(np.percentile(y[m], 10)),
                                                    "observed_p90": float(np.percentile(y[m], 90))}
    out["points"] = [{"kind": p["kind"], "predicted": float(p["predicted"]), "observed": float(p["coverage"])}
                     for p in pairs]
    return out


# ---------------------------------------------------------------- B-D. laboratory datasets left out
def summarize(per):
    """per: {dataset: {method: [runs]}} -> mean over runs, then over datasets."""
    out = {}
    for m in next(iter(per.values())):
        v = {d: RB.avg(per[d][m]) for d in per}
        cov = [x["coverage"] for x in v.values()]
        out[m] = {"coverage": float(np.mean(cov)), "min": float(np.min(cov)), "max": float(np.max(cov)),
                  "n_at_least_90": int(sum(c >= 89.95 for c in cov)),
                  "first": float(np.mean([x["first"] for x in v.values()])),
                  "is_over_own": float(np.exp(np.mean(np.log([x["is_over_own"] for x in v.values()])))),
                  "width_over_own": float(np.exp(np.mean(np.log([x["width_over_own"] for x in v.values()]))))}
    return out


def laboratory(df):
    ladder, frontier, variants = {}, {}, {}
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
        qg = np.array([fsq(rv[labv == g]) for g in groups])
        ev = lambda q: RB.evaluate(err, q, own)  # noqa: E731
        fixed = lambda v: {c: np.full(len(err[c]), v[c] if isinstance(v, dict) else v) for c in cells}  # noqa: E731

        def rule_for(part):
            nv_first = first_by_cell(rough(Xv, part), cellv)
            na_first = first_by_cell(rough(Xa, part), cell)
            nz = np.array([np.mean([nv_first[c] for c in np.unique(cellv[labv == g])]) for g in groups])
            coef, margin = fit(nz, qg)
            base = {c: float(np.exp(np.polyval(coef, np.log(max(na_first[c], 1e-9))))) for c in cells}
            return coef, margin, base, na_first

        # B. ladder (nu over all 19 steps, as in the paper)
        coef, margin, base, na_first = rule_for(VARIANTS["nu"])
        nvw, naw = rough(Xv), rough(Xa)
        floor = float(np.quantile(nvw[nvw > 0], 0.01))
        b = float(coef[0])
        qn_fit = fsq(rv / np.maximum(nvw, floor) ** b) * np.maximum(naw, floor) ** b
        pop = float(np.exp(np.polyval(coef, np.log(np.mean(list(na_first.values()))))))
        q = {"normalized": RB.by_cell(RB.normalized(rv, nvw, naw, floor), cell, cells),
             "normalized_fitted": RB.by_cell(qn_fit, cell, cells),
             "population_rule": fixed(pop),
             "population_rule_margin": fixed(pop * margin),
             "cell_rule": fixed(base),
             "cell_rule_margin": fixed({c: margin * base[c] for c in cells}),
             "cell_rule_update": {c: track(err[c], base[c], 0.1) for c in cells},
             "protocol": {c: track(err[c], margin * base[c], 0.1) for c in cells}}
        for k, v in q.items():
            ladder.setdefault(d, {}).setdefault(k, []).append(ev(v))
        # C. frontier
        for s in STARTS:
            k0 = {c: (margin if s == "margin" else float(s)) * base[c] for c in cells}
            for e in ETAS:
                qq = fixed(k0) if e == "fixed" else {c: track(err[c], k0[c], float(e)) for c in cells}
                frontier.setdefault(d, {}).setdefault(f"{s}|{e}", []).append(ev(qq))
        oc = {c: run_cell(err[c], margin * base[c]) for c in cells}
        for k in ("aci", "own_history"):
            frontier[d].setdefault(f"margin|{k}", []).append(ev({c: oc[c][k] for c in cells}))
        frontier[d].setdefault("pooled|fixed", []).append(ev(fixed(fsq(rv))))
        frontier[d].setdefault("pooled|0.1", []).append(ev({c: track(err[c], fsq(rv), 0.1) for c in cells}))
        frontier[d].setdefault("own|fixed", []).append(ev(own))
        # D. roughness variants
        for name, part in VARIANTS.items():
            cf, mg, bs, _ = rule_for(part)
            variants.setdefault(name, {}).setdefault(d, {}).setdefault("start", []).append(
                ev(fixed({c: mg * bs[c] for c in cells})))
            variants[name][d].setdefault("protocol", []).append(ev({c: track(err[c], mg * bs[c], 0.1) for c in cells}))
            variants[name][d].setdefault("margin", []).append({"coverage": mg, "first": 0, "is_over_own": 1,
                                                               "width_over_own": 1, "slope": float(cf[0])})
        print(f"[round3] {os.path.basename(f)}", flush=True)
    out_var = {}
    for name, per in variants.items():
        s = summarize({d: {k: v for k, v in x.items() if k != "margin"} for d, x in per.items()})
        s["margin_mean"] = float(np.mean([np.mean([r["coverage"] for r in x["margin"]]) for x in per.values()]))
        s["slope_mean"] = float(np.mean([np.mean([r["slope"] for r in x["margin"]]) for x in per.values()]))
        out_var[name] = s
    return {"ladder": summarize(ladder), "ladder_per_dataset": {d: {k: RB.avg(v)["coverage"] for k, v in x.items()}
                                                               for d, x in ladder.items()},
            "frontier": summarize(frontier), "variants": out_var}


# ---------------------------------------------------------------- B. external datasets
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
    rule = lambda n: float(np.exp(a + b * np.log(max(n, 1e-9))))  # noqa: E731
    naw = rough(X.astype(float))
    first = first_by_cell(naw, cell)
    base = {c: rule(first[c]) for c in cs}
    floor = float(np.quantile(V["nu"][V["nu"] > 0], 0.01))
    qn_fit = fsq(V["r"] / np.maximum(V["nu"], floor) ** b) * np.maximum(naw, floor) ** b
    fixed = lambda v: {c: np.full(len(err[c]), v[c] if isinstance(v, dict) else v) for c in cs}  # noqa: E731
    pop = rule(float(np.mean(list(first.values()))))
    q = {"normalized": RB.by_cell(RB.normalized(V["r"], V["nu"], naw, floor), cell, cs),
         "normalized_fitted": RB.by_cell(qn_fit, cell, cs),
         "population_rule": fixed(pop), "population_rule_margin": fixed(pop * margin),
         "population_rule_all_windows": fixed(x0["q_label_free"]),
         "cell_rule": fixed(base), "cell_rule_margin": fixed({c: margin * base[c] for c in cs}),
         "cell_rule_update": {c: track(err[c], base[c], 0.1) for c in cs},
         "protocol": {c: track(err[c], x0["q_label_free"] * margin, 0.1) for c in cs},
         "protocol_cell_start": {c: track(err[c], margin * base[c], 0.1) for c in cs}}
    res = {k: RB.evaluate(err, v, own) for k, v in q.items()}
    # 95% whole-cell bootstrap of coverage for every row, as for the rows of external_validation.py
    rng = np.random.default_rng(0)
    pick = rng.integers(0, len(cs), size=(N_BOOT, len(cs)))
    n = np.array([len(err[c]) for c in cs])
    for k, v in q.items():
        hit = np.array([int(np.sum(err[c] <= v[c])) for c in cs])
        cov = 100 * hit[pick].sum(1) / n[pick].sum(1)
        res[k]["lo"], res[k]["hi"] = float(np.percentile(cov, 2.5)), float(np.percentile(cov, 97.5))
    return res


# ---------------------------------------------------------------- D. Spearman of q90 and roughness
def spearman_variants(V, fleet_val):
    """Own 90% quantile of each population against its mean first-window roughness, three versions."""
    rows = {}
    for g in LAB:
        m = V["lab"] == g
        rows[g] = (fsq(V["r"][m]), {n: float(np.mean(list(first_by_cell(rough(V["X"][m], p), V["cell"][m]).values())))
                                    for n, p in VARIANTS.items()})
    rows.update(fleet_val)
    q = np.array([v[0] for v in rows.values()])
    return {n: float(spearmanr(q, [v[1][n] for v in rows.values()])[0]) for n in VARIANTS} | {"populations": list(rows)}


def lab_validation_x():
    V = RB.lab_validation()
    c = load(f"{C}/processed.npz")
    std, mean = c["soh_std"].item(), c["soh_mean"].item()
    s = np.array([std[d] for d in c["lab_val"]])
    m = np.array([mean[d] for d in c["lab_val"]])
    cyc = c["window_cycle_indices_val"][:, 0]
    o = np.lexsort((cyc, c["cell_val"]))
    X = c["X_val"][:, :, 0] * s[:, None] + m[:, None]
    return {**{k: v[o] for k, v in V.items()}, "X": X[o]}


# ---------------------------------------------------------------- E. the fleet
def fleet_ci():
    """review_baselines.fleet, with vehicle-bootstrap intervals and the validation quantities for D."""
    from deployment_checks import FIELD
    import torch
    from model import build_model, mc_dropout_predict
    z = load(f"{C}/field_processed.npz")
    fm, fs = z["soh_mean"].item(), z["soh_std"].item()
    lab = load(f"{C}/processed.npz")
    ls = lab["soh_std"].item()
    mu, sd = float(np.mean(list(lab["soh_mean"].item().values()))), float(np.mean(list(ls.values())))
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
        pred = mc_dropout_predict(model, torch.tensor((((X - mu) / sd)[..., None]).astype(np.float32)),
                                  batch_size=2048)[0].numpy()
        err[p], Xs[p], cyc[p] = np.abs(y - (pred * sd + mu)), X, z[f"window_cycle_indices_{p}"][:, 0]
    law = json.load(open(os.path.join(O, "label_free_law_frozen.json")))
    lab_groups = [g for g in law["groups"] if g in LAB]
    coef, margin = fit(np.array([law["noise"][law["groups"].index(g)] for g in lab_groups]),
                       np.array([law["q90"][law["groups"].index(g)] for g in lab_groups]))
    ref = json.load(open(os.path.join(O, "review_baselines.json")))["fleet"]
    out, val = {"margin_lab_only": margin}, {}
    rng = np.random.default_rng(1)
    for d in FIELD:
        mt, mv = z["lab_test"] == d, z["lab_val"] == d
        idx = np.flatnonzero(mt)
        idx = idx[np.lexsort((cyc["test"][idx], z["cell_test"][idx]))]
        cell, r = z["cell_test"][idx], err["test"][idx]
        cs = list(dict.fromkeys(cell))
        e = RB.by_cell(r, cell, cs)
        first_nu = {c: float(np.mean(np.abs(np.diff(Xs["test"][idx][cell == c][0])))) for c in cs}
        start = {c: margin * float(np.exp(np.polyval(coef, np.log(max(first_nu[c], 1e-6))))) for c in cs}
        qs = {"pooled": {c: np.full(len(e[c]), q_soh) for c in cs},
              "pooled_online": {c: run_cell(e[c], q_soh)["tracking"] for c in cs},
              "rough_fixed": {c: np.full(len(e[c]), start[c]) for c in cs},
              "protocol": {c: run_cell(e[c], start[c])["tracking"] for c in cs}}
        out[d] = {"vehicles": len(cs), "windows": int(len(r))}
        for k, q in qs.items():
            hit = {c: e[c] <= q[c] for c in cs}
            cov = 100 * float(np.mean(np.concatenate(list(hit.values()))))
            fst = 100 * float(np.mean(np.concatenate([h[:FIRST] for h in hit.values()])))
            assert abs(cov - ref[d][k]["coverage"]) < 1e-6, (d, k)
            bc, bf = [], []
            for _ in range(N_BOOT):
                pick = rng.choice(len(cs), len(cs))
                bc.append(100 * np.mean(np.concatenate([hit[cs[i]] for i in pick])))
                bf.append(100 * np.mean(np.concatenate([hit[cs[i]][:FIRST] for i in pick])))
            out[d][k] = {"coverage": cov, "lo": float(np.percentile(bc, 2.5)), "hi": float(np.percentile(bc, 97.5)),
                         "first": fst, "first_lo": float(np.percentile(bf, 2.5)), "first_hi": float(np.percentile(bf, 97.5)),
                         "vehicles_below_80": int(sum(np.mean(h) < 0.8 for h in hit.values()))}
        # validation vehicles: own quantile and first-window roughness, for D
        iv = np.flatnonzero(mv)
        iv = iv[np.lexsort((cyc["val"][iv], z["cell_val"][iv]))]
        val[d] = (fsq(err["val"][iv]), {n: float(np.mean(list(first_by_cell(rough(Xs["val"][iv], p), z["cell_val"][iv]).values())))
                                        for n, p in VARIANTS.items()})
    return out, val


def main():
    df = pd.read_pickle(os.path.join(C, "soh_table.pkl"))
    out = {"relation_accuracy": relation_accuracy()}
    V = lab_validation_x()
    out["fleet"], fleet_val = fleet_ci()
    out["spearman"] = spearman_variants(V, fleet_val)
    out["external"] = {"HUST": external("external_hust_predictions.npz", "external_validation.json", V),
                       "Tongji": external("external_tongji_predictions.npz", "external_validation_tongji.json", V)}
    out["laboratory"] = laboratory(df)
    with open(os.path.join(O, "review_round3.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    ra = {k: v for k, v in out["relation_accuracy"].items() if k != "points"}
    print("relation", json.dumps(ra, indent=0))
    print("spearman", out["spearman"])
    print("fleet", json.dumps(out["fleet"], indent=0))
    for n, e in out["external"].items():
        print(n, {k: (round(v["coverage"], 1), round(v["is_over_own"], 2), round(v["first"], 1)) for k, v in e.items()})
    L = out["laboratory"]
    for k, v in L["ladder"].items():
        print("ladder", k, {a: round(b, 2) for a, b in v.items()})
    for k, v in L["frontier"].items():
        print("frontier", k, {a: round(b, 2) for a, b in v.items()})
    for n, v in L["variants"].items():
        print("variant", n, {k: (x if not isinstance(x, dict) else {a: round(b, 2) for a, b in x.items()}) for k, x in v.items()})


if __name__ == "__main__":
    main()
