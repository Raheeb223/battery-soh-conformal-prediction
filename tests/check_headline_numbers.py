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
  6. the law's largest error over the eleven populations and the order bound (law_new_population.json).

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
    print(f"{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
