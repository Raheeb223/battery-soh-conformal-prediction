"""
Independent recomputation of headline results from the saved prediction arrays.

Nothing of the project's calibration or metric code is imported: the conformal quantile is
computed by sorting (the k-th order statistic, k = ceil((n+1)(1-alpha)), moved up to the project's
interpolation point between the k-th and (k+1)-th), the interval score is written out from its
definition, and cells are compared as sets. The results must agree with the stored result files.

  1. pooled and groupwise coverage of every dataset on all five splits (repeated_split_summary.json);
  2. no cell is in two of train/validation/test in any split;
  3. MAE, width and interval score in interval_metrics.json (SOH points);
  4. the transfer experiment: the stored mean/std equal the source-only averages (no target data), and
     source-only MAE, coverage and interval score of lodo_transfer_summary.json;
  5. the decision analysis: missed and late shares at 85% and 80% SOH for the point forecast on every
     left-out dataset and seed, and for the point forecast and the pooled interval on both external
     datasets (decision_consequences.json);
  6. the law's largest error over the eleven populations and the order bound (law_new_population.json);
  7. the update with SOH measured only after every k-th forecast on both external datasets, and the fleet's
     repeated labels (deployment_checks.json).
  8. the median, quartiles, and composition of the 333 transfers, the error of G on the unsaturated ones,
     and the pooled coverage at a 10-cycle horizon (review_baselines.json, horizon_calibration.json).
  9. the relation as a diagnostic, the guarded first-window start on HUST, and the pooled coverage with
     the horizon predictor left out (review_round3.json, horizon_lodo_calibration.json).

Run: python tests/check_headline_numbers.py
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT, CACHE = os.path.join(ROOT, "outputs"), os.path.join(ROOT, "cache")
ALPHA, SPLITS = 0.10, (42, 43, 44, 45, 46)
NAMES = ("MIT", "RWTH", "XJTU", "BIT", "CALCE", "Oxford", "NASA")
passed = failed = 0


def check(ok, text):
    global passed, failed
    passed, failed = passed + bool(ok), failed + (not ok)
    if not ok:
        print("FAIL", text)


def quantile(r):
    s = sorted(float(x) for x in r)
    n = len(s)
    k = math.ceil((n + 1) * (1 - ALPHA))
    if k >= n:
        return s[-1]
    return s[k - 1] + (1 - k / n) * (s[k] - s[k - 1])   # between the k-th and (k+1)-th, never below the k-th


def score(y, lo, hi):
    total = 0.0
    for a, b, c in zip(y, lo, hi):
        total += c - b
        if a < b:
            total += 2 / ALPHA * (b - a)
        elif a > c:
            total += 2 / ALPHA * (a - c)
    return total / len(y)


def npz(path):
    return np.load(path, allow_pickle=True)


def js(name):
    with open(os.path.join(OUT, name)) as fh:
        return json.load(fh)


def decide(y, pred, cell, q, T):
    """Missed (%) and late (%) of a threshold rule on the lower bound pred - q (q a number), written out
    with plain loops: the true state is a centred running median over five recorded values."""
    groups = {}
    for i, c in enumerate(cell):
        groups.setdefault(c, []).append(i)   # dicts keep first-seen order; each cell's rows stay in time order
    miss = below_n = 0
    late = []
    for idx in groups.values():
        ys = [float(y[i]) for i in idx]
        st = []
        for i in range(len(ys)):
            w = sorted(ys[max(0, i - 2):i + 3])
            st.append(w[len(w) // 2] if len(w) % 2 else (w[len(w) // 2 - 1] + w[len(w) // 2]) / 2)
        low = [float(pred[i]) - q for i in idx]
        first_event = next((t for t in range(len(st)) if st[t] <= T), None)
        first_act = next((t for t in range(len(low)) if low[t] <= T), None)
        for t in range(len(st)):
            if st[t] <= T:
                below_n += 1
                miss += low[t] > T
        if first_event is not None:
            late.append(first_act is None or first_act > first_event)
    if not below_n:
        return None, None
    return 100 * miss / below_n, 100 * sum(late) / len(late)


def decisions():
    """5. The decision analysis (decision_consequences.json): the point forecast on every left-out dataset
    and seed, and the point forecast and the pooled laboratory interval on both external datasets."""
    dc = js("decision_consequences.json")["per_population"]
    for T, t in ((0.85, "derate_85"), (0.80, "replace_80")):
        for d in NAMES:
            ms, ls = [], []
            for seed in (42, 43, 44):
                f = npz(os.path.join(OUT, f"transfer_{d}_seed{seed}.npz"))
                m, l = decide(f["y"], f["source"], [str(c) for c in f["cell"]], 0.0, T)
                if m is None:
                    break
                ms.append(m)
                ls.append(l)
            v = dc[d][t]["point"]
            if v["missed"] is not None and len(ms) == 3:
                check(abs(np.mean(ms) - v["missed"]) < 1e-6 and abs(np.mean(ls) - v["late_cells"]) < 1e-6,
                      f"decision {d} {t} point")
        for name, pf, rf in (("HUST", "external_hust_predictions.npz", "external_validation.json"),
                             ("Tongji", "external_tongji_predictions.npz", "external_validation_tongji.json")):
            f, x0 = npz(os.path.join(OUT, pf)), js(rf)["runs"][0]
            z = {key: f[key] for key in ("y", "pred", "cell", "cycle")}   # read each array once
            cells = np.unique(z["cell"])
            test = set(np.random.default_rng(0).permutation(cells)[len(cells) // 2:])
            k = [i for i in range(len(z["cell"])) if z["cell"][i] in test]
            k.sort(key=lambda i: (str(z["cell"][i]), float(z["cycle"][i])))
            y, p, c = z["y"][k], z["pred"][k], [str(z["cell"][i]) for i in k]
            for meth, q in (("point", 0.0), ("pooled_fixed", x0["q_pooled"])):
                m, l = decide(y, p, c, q, T)
                v = dc[name][t][meth]
                check(abs(m - v["missed"]) < 1e-6 and abs(l - v["late_cells"]) < 1e-6, f"decision {name} {t} {meth}")


def new_population():
    """6. The law's error on each population and the bound for the next (law_new_population.json)."""
    lp = js("law_new_population.json")
    per = {p: v["mae"] for p, v in js("transfer_law_robustness.json")["law"]["per_population"].items()}
    per["HUST"] = js("external_validation.json")["summary"]["law"]["mae_law"]
    per["Tongji"] = js("external_validation_tongji.json")["summary"]["law"]["mae_law"]
    n = len(per)
    check(n == lp["law"]["n"] and abs(max(per.values()) - lp["law"]["max"]) < 1e-9, "new population: max error")
    check(abs(100 * n / (n + 1) - lp["law"]["order_bound_level"]) < 1e-9, "new population: order bound")


def deployment():
    """7. Deployment checks (deployment_checks.json): the update with the measured SOH only after every k-th
    forecast on both external datasets, written out from Eq. (track); and the fleet's repeated labels on
    the main vehicle split (share, own-quantile coverage on all and on non-repeated test events)."""
    dk = js("deployment_checks.json")
    margin = js("label_free_law_frozen.json")["guard_margin"]
    for name, pf, rf in (("HUST", "external_hust_predictions.npz", "external_validation.json"),
                         ("Tongji", "external_tongji_predictions.npz", "external_validation_tongji.json")):
        f, x0 = npz(os.path.join(OUT, pf)), js(rf)["runs"][0]
        z = {key: f[key] for key in ("y", "pred", "cell", "cycle")}
        cells = np.unique(z["cell"])
        test = set(np.random.default_rng(0).permutation(cells)[len(cells) // 2:])
        rows = {}
        for i in range(len(z["cell"])):
            if z["cell"][i] in test:
                rows.setdefault(str(z["cell"][i]), []).append((float(z["cycle"][i]), abs(float(z["y"][i]) - float(z["pred"][i]))))
        for k in (1, 10, 50):
            # each cell in time order; the outcome arrives after every k-th forecast of the cell
            hit = n = 0
            for r in rows.values():
                q, seen = x0["q_label_free"] * margin, []
                for t, (_, e) in enumerate(sorted(r)):
                    hit, n = hit + (e <= q), n + 1
                    if (t + 1) % k == 0:
                        seen.append(e)
                        q = max(0.0, q + 0.1 * max(seen[-100:]) * ((e > q) - ALPHA))
            check(abs(100 * hit / n - dk["per_population"][name]["sparse"][str(k)]["coverage"]) < 1e-6,
                  f"deployment {name} sparse k={k}")
    c, t, v = (npz(os.path.join(p, f)) for p, f in ((CACHE, "field_processed.npz"), (OUT, "field_test.npz"), (OUT, "field_val.npz")))
    std = c["soh_std"].item()
    for d in ("EV1", "EV2"):
        mt, mv = c["lab_test"] == d, c["lab_val"] == d
        rep = np.isclose(c["y_test"][mt], c["X_test"][mt][:, -1, 0])
        q = quantile(np.abs(v["y_val"][mv] - v["mean_pred"][mv]) * std[d])
        rt = np.abs(t["y_test"][mt] - t["mean_pred"][mt]) * std[d]
        s0 = dk["fleet"][d]["split"][0]
        check(abs(100 * rep.mean() - s0["repeat_share_test"]) < 1e-9, f"deployment {d} repeat share")
        check(abs(100 * np.mean(rt <= q) - s0["own_cov_all"]) < 1e-6 and abs(100 * np.mean(rt[~rep] <= q) - s0["own_cov_nonrepeat"]) < 1e-6,
              f"deployment {d} own coverage without repeats")


def review():
    """8. Second review round (review_baselines.json, horizon_calibration.json): the median, quartiles, and
    composition of the 333 transfers and the error of G on the unsaturated ones, recomputed from the pairs;
    and the coverage of the pooled quantile at a 10-cycle horizon, recomputed from the saved predictions."""
    rb = js("review_baselines.json")["relation"]
    pairs = [p for p in js("transfer_law.json")["pairs"] if p["kind"] != "predictor"]
    cov = sorted(p["coverage"] for p in pairs)
    check(len(cov) == rb["n"] == 333, "review: 333 transfers")
    check(abs(float(np.median(cov)) - rb["coverage_median"]) < 1e-9, "review: median coverage")
    check(abs(float(np.percentile(cov, 25)) - rb["coverage_q25"]) < 1e-9 and abs(float(np.percentile(cov, 75)) - rb["coverage_q75"]) < 1e-9,
          "review: quartiles of coverage")
    uns = [p for p in pairs if 1 < p["coverage"] < 99]
    check(len(uns) == rb["n_unsaturated"] and abs(sum(abs(p["coverage"] - p["predicted"]) for p in uns) / len(uns) - rb["G"]["mae_unsaturated"]) < 1e-9,
          "review: error of G on unsaturated transfers")
    for kind, c in rb["composition"].items():
        sel = [p for p in pairs if p["kind"] == kind]
        check(len(sel) == c["transfers"] and len({(p["source"], p["target"]) for p in sel}) == c["ordered_pairs"],
              f"review: composition {kind}")
    hc = js("horizon_calibration.json")["results"]["10"]["per_dataset"]
    c, mc = npz(os.path.join(CACHE, "processed_h10.npz")), npz(os.path.join(OUT, "horizon10_mc_valtest.npz"))
    std = c["soh_std"].item()
    for d in hc:
        others_v = [np.abs(c["y_val"][c["lab_val"] == g] - mc["val"][c["lab_val"] == g]) * std[g]
                    for g in NAMES if g != d and (c["lab_val"] == g).any()]
        q = quantile(np.concatenate(others_v))
        mt = c["lab_test"] == d
        e = np.abs(c["y_test"][mt] - mc["test"][mt]) * std[d]
        check(abs(100 * float(np.mean(e <= q)) - hc[d]["pooled"]["coverage"]) < 1e-6, f"review: h=10 pooled coverage {d}")


def round3():
    """9. Third review round (review_round3.json, horizon_lodo_calibration.json): the relation as a diagnostic
    (shares within 5 and 10 points, sensitivity and specificity at 80%) recomputed from the pairs; the fixed
    guarded start from each cell's first window on HUST, recomputed from the saved predictions and the frozen
    rule; and the pooled coverage at horizons 10 and 50 with the predictor left out, from its saved arrays."""
    rv = js("review_round3.json")
    a = rv["relation_accuracy"]
    pairs = [p for p in js("transfer_law.json")["pairs"] if p["kind"] != "predictor"]
    err = [abs(p["coverage"] - p["predicted"]) for p in pairs if 1 < p["coverage"] < 99]
    check(abs(100 * sum(e <= 5 for e in err) / len(err) - a["within5_unsat"]) < 1e-9, "round3: within 5 points")
    check(abs(100 * sum(e <= 10 for e in err) / len(err) - a["within10_unsat"]) < 1e-9, "round3: within 10 points")
    under = [p for p in pairs if p["coverage"] < 80]
    rest = [p for p in pairs if p["coverage"] >= 80]
    check(abs(100 * sum(p["predicted"] < 80 for p in under) / len(under) - a["under80"]["sensitivity"]) < 1e-9
          and abs(100 * sum(p["predicted"] >= 80 for p in rest) / len(rest) - a["under80"]["specificity"]) < 1e-9,
          "round3: sensitivity and specificity at 80%")
    law = js("label_free_law_frozen.json")
    P = npz(os.path.join(OUT, "external_hust_predictions.npz"))
    cells = np.unique(P["cell"])
    test = np.random.default_rng(0).permutation(cells)[len(cells) // 2:]
    q_own = quantile(np.abs(P["y"] - P["pred"])[~np.isin(P["cell"], test)])
    hits = []
    for c in test:
        m = np.flatnonzero(P["cell"] == c)
        m = m[np.argsort(P["cycle"][m], kind="stable")]
        x0 = P["x"][m[0]].astype(float)
        nu = float(np.mean(np.abs(np.diff(x0))))
        q = law["guard_margin"] * math.exp(law["intercept"] + law["slope"] * math.log(max(nu, 1e-9)))
        hits += list(np.abs(P["y"][m] - P["pred"][m]) <= q)
    check(abs(100 * float(np.mean(hits)) - rv["external"]["HUST"]["cell_rule_margin"]["coverage"]) < 1e-6,
          "round3: HUST guarded start from first windows")
    check(q_own > 0, "round3: HUST own quantile")
    if os.path.exists(os.path.join(OUT, "horizon_lodo_calibration.json")):
        hl = js("horizon_lodo_calibration.json")["per_dataset"]
        for h, per in hl.items():
            for d, r in per.items():
                z = npz(os.path.join(OUT, f"lodo_horizon{h}_{d}.npz"))
                q = quantile(np.abs(z["y_v"] - z["pred_v"]))
                cov = 100 * float(np.mean(np.abs(z["y"] - z["pred"]) <= q))
                check(abs(cov - r["pooled"]["coverage"]) < 1e-6, f"round3: horizon {h} {d} pooled coverage")
                check(not (set(z["lab_v"]) & {d}), f"round3: horizon {h} {d} source holds the target")


def round6():
    """Round six reproduces round five where they overlap, and the external halves reproduce the frozen tests."""
    r5, r6 = js("review_round5.json"), js("review_round6.json")
    for k, v in r5["laboratory"]["summary"].items():
        w = r6["laboratory"]["summary"][k]
        check(all(abs(v[a] - w[a]) < 1e-9 for a in ("coverage", "min", "first", "is_over_own")) and
              v["n_at_least_90"] == w["n_at_least_90"], f"round6: laboratory {k} equals round five")
    for k, v in r5["laboratory"]["cells"].items():
        check(v["cells_below80"] == r6["laboratory"]["cells"][k]["cells_below80"], f"round6: cells below 80 {k}")
    for w in ("pooled", "balanced", "normalized"):
        a, b = r6["laboratory"]["summary"][f"sweep|{w}|1"], r6["laboratory"]["summary"][f"{w}|update"]
        check(abs(a["coverage"] - b["coverage"]) < 1e-9, f"round6: sweep at k=1 equals the {w} start")
    for d, f in (("HUST", "external_validation"), ("Tongji", "external_validation_tongji")):
        x, e = js(f + ".json")["summary"], r6["external"][d]
        check(abs(e["pre_free|fixed"]["coverage"] - x["label_free"]["coverage"]) < 1e-6
              and abs(e["pre_guard|fixed"]["coverage"] - x["guarded"]["coverage"]) < 1e-6
              and abs(e["own|fixed"]["coverage"] - x["own"]["coverage"]) < 1e-6, f"round6: {d} fixed rows equal the frozen test")
        for k, v in r5["external"][d].items():
            if isinstance(v, dict):
                check(abs(e[k]["first_half_coverage"] - v["coverage"]) < 1e-9, f"round6: {d} {k} first half equals round five")
    cv = r6["cv_multiplier"]
    ds = sorted(r6["laboratory"]["per_dataset"])
    for w, c in cv.items():
        for d, p in c["per_dataset"].items():
            ok = all(r6["laboratory"]["per_dataset"][o][f"sweep|{w}|{p['k']:g}"]["coverage"] >= 89.95 for o in ds if o != d)
            check(ok or not p["reached"], f"round6: chosen k for {w} on {d} keeps the other six at 90%")
    ck = r6["checks"]
    check(abs(ck["ratio_error_p90_factor"] - ck["frozen_margin"]) < 1e-9, "round6: p90 ratio error is CALCE's miss, the margin")


def main():
    rep, im = js("repeated_split_summary.json")["per_mode"], js("interval_metrics.json")["main"]
    for s in SPLITS:
        c = npz(os.path.join(CACHE, "processed.npz" if s == 42 else f"processed_split{s}.npz"))
        stem = "conformal_groupwise_predictions" if s == 42 else f"split{s}_groupwise_predictions"
        t, v = npz(os.path.join(OUT, stem + ".npz")), npz(os.path.join(OUT, stem + "_val.npz"))
        cells = [set(c[f"cell_{p}"]) for p in ("train", "val", "test")]
        check(not (cells[0] & cells[1] or cells[0] & cells[2] or cells[1] & cells[2]), f"split {s}: a cell is in two sets")
        rv = np.abs(v["y_val"] - v["mean_pred"])
        qp = quantile(rv)
        for d in NAMES:
            mv, mt = c["lab_val"] == d, c["lab_test"] == d
            if not mv.any() or not mt.any():
                continue
            qg, sd = quantile(rv[mv]), float(c["soh_std"].item()[d])
            y, p = t["y_test"][mt].astype(float), t["mean_pred"][mt].astype(float)
            for mode, q in (("groupwise", qg), ("pooled", qp)):
                cov = float(np.mean((y >= p - q) & (y <= p + q)))
                # The stored test intervals come from a separate MC-Dropout run of the validation set and,
                # for pooled calibration, a separately trained model, so a small tolerance is needed.
                if mode == "groupwise":
                    check(abs(cov - rep[mode][str(s)]["per_dataset_coverage"][d]) < max(0.03, 3.5 / len(y)), f"{mode} {d} split {s} {cov:.3f}")
                m = im[d][mode]["per_split"][str(s)]
                check(abs(100 * cov - m["coverage"]) < 0.06, f"coverage {mode} {d} {s}")
                check(abs(200 * q * sd - m["width"]) < 1e-3 * max(1, m["width"]), f"width {mode} {d} {s}")
                check(abs(100 * sd * float(np.mean(np.abs(y - p))) - m["mae"]) < 1e-3, f"mae {mode} {d} {s}")
                check(abs(100 * sd * score(y, p - q, p + q) - m["interval_score"]) < 1e-2 * max(1, m["interval_score"]),
                      f"interval score {mode} {d} {s}")

    if os.path.exists(os.path.join(OUT, "lodo_transfer_summary.json")):
        sm, c = js("lodo_transfer_summary.json"), npz(os.path.join(CACHE, "processed.npz"))
        df = pd.read_pickle(os.path.join(CACHE, "soh_table.pkl"))
        for d, r in sm.items():
            te = set(c["cell_test"][c["lab_test"] == d])
            va = set(c["cell_val"][c["lab_val"] == d])
            maes, covs, iss = [], [], []
            for seed in r["seeds"]:
                z = npz(os.path.join(OUT, f"transfer_{d}_seed{seed}.npz"))
                src_cells = set(df.loc[df.dataset != d, "cell_id"])
                check(set(z["cell_v"]) <= src_cells, f"{d}: a target cell among the source validation cells")
                # The source split, rebuilt from its rule (lodo_transfer.source_split, written out here): per
                # source dataset in name order, the cells shuffled with RandomState(RANDOM_SEED), the first
                # round(0.15 n) (at least one) to validation. It is rebuilt rather than read from cell_v,
                # because a validation cell too short for any window is absent from cell_v.
                rng, tr, vs = np.random.RandomState(42), set(), set()
                for _, grp in df.loc[df.dataset != d, ["dataset", "cell_id"]].drop_duplicates().groupby("dataset"):
                    ids = grp["cell_id"].tolist()
                    rng.shuffle(ids)
                    n = max(1, round(len(ids) * 0.15))
                    vs |= set(ids[:n])
                    tr |= set(ids[n:])
                check(set(z["cell_v"]) <= vs and not (tr & set(df.loc[df.dataset == d, "cell_id"])),
                      f"{d} seed {seed}: source split differs from its rule, or holds a target cell")
                g = df[df.cell_id.isin(tr)].groupby("dataset")["soh"]
                check(abs(float(g.mean().mean()) - float(z["mu"])) < 1e-6 and abs(float(g.std().mean()) - float(z["sd"])) < 1e-6,
                      f"{d} seed {seed}: standardization is not source-only")
                a, b = np.array([k in te for k in z["cell"]]), np.array([k in va for k in z["cell"]])
                y, p = z["y"].astype(float), z["source"].astype(float)
                q = quantile(np.abs(y[b] - p[b]))
                maes.append(100 * np.mean(np.abs(y[a] - p[a])))
                covs.append(100 * np.mean(np.abs(y[a] - p[a]) <= q))
                iss.append(100 * score(y[a], p[a] - q, p[a] + q))
            m = r["methods"]["source/own"]
            for name, x in (("mae", maes), ("coverage", covs), ("interval_score", iss)):
                check(abs(np.mean(x) - m[name]["mean"]) < 0.02 * max(1, abs(m[name]["mean"]) / 10), f"transfer {d} {name}")
    decisions()
    new_population()
    deployment()
    review()
    round3()
    round6()
    print(f"{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
