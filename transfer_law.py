"""
Why does a calibration quantile fail on another population? Test of one explanation: the coverage of a
transferred quantile is set by a single number, the ratio of the source's to the target's own
calibration quantile (the error-scale ratio), whatever the kind of shift.

For a source group A and a target group B, with the same fixed predictor,
    q_A, q_B : 90% conformal quantiles of the absolute errors (SOH units) of A's and B's validation cells,
    x        : q_A / q_B, the error-scale ratio,
    C(A->B)  : share of B's TEST windows with an absolute error of at most q_A.
q_A and q_B come from validation cells and C from test cells, so nothing is fixed by construction.

Shifts (every pair A != B):
  dataset   : the seven laboratory datasets, main model, every cell-level split;
  predictor : the same pairs with the persistence forecast instead of the network;
  unseen    : the source-only leave-one-dataset-out models (lodo_transfer.py): A is the pooled
              validation cells of the source datasets, B the left-out dataset;
  condition : charging condition within one dataset (MIT C-rate, XJTU charge rate, BIT profile) and
              charging current / cell temperature within one vehicle manufacturer;
  field     : laboratory dataset -> vehicle manufacturer and back (laboratory model), and
              manufacturer -> manufacturer (field model, every vehicle-level split).

Scale law. G(x) = mean over groups B of P(|e|_B <= x q_B) (test errors, each group and split equally
weighted) is the coverage expected at ratio x if all groups share one error shape. Every pair is
predicted by G estimated WITHOUT the target group, and the prediction is compared with the measured
coverage: mean absolute error and R^2, against assuming that the nominal 90% holds.

What sets the scale. Across the seven laboratory datasets and the two vehicle manufacturers, log q_B is
regressed on the log of the median absolute cycle-to-cycle SOH change inside B's validation input
windows (history noise); Spearman correlation and leave-one-group-out prediction error (a factor).

Output: outputs/transfer_law.json
Run:    python transfer_law.py      (CPU; after interval_metrics.py, charging_metadata.py, lodo_transfer.py)
"""
import glob
import json
import os
import re

import numpy as np
from scipy.stats import spearmanr

import charging_sensitivity as CS
import config
from interval_metrics import DATASETS, FIELD, SPLITS, files, fsq, load, residuals

O, C = config.OUTPUT_DIR, config.CACHE_DIR


def cover(r, q):
    return 100 * float(np.mean(r <= q))


def pair(kind, a, b, qa, qb, rt, split, n_cells=None):
    return {"kind": kind, "source": a, "target": b, "split": split, "q_source": float(qa), "q_target": float(qb),
            "ratio": float(qa / qb), "coverage": cover(rt, qa), "own_coverage": cover(rt, qb)}


def field_arrays(s, model):
    """val and test absolute errors of one vehicle-level split, SOH units: {part: {EV: errors}}."""
    sfx = "" if s == 42 else f"_split{s}"
    std = load(f"{C}/field_processed{sfx}.npz")["soh_std"].item()
    out = {}
    for p in ("val", "test"):
        z = load(f"{O}/field_labmodel_{p}.npz" if model == "lab" else f"{O}/field{sfx}_{p}.npz")
        r = np.abs(z[f"y_{p}"] - z["mean_pred"])
        out[p] = {d: r[z[f"lab_{p}"] == d] * std[d] for d in FIELD}
    return out


def collect():
    pairs, scaled = [], []
    cond, _ = CS.conditions()
    for s in SPLITS:
        R = residuals(s)
        for kind, kv, kt in (("dataset", "rv", "rt"), ("predictor", "pv", "pt")):
            ok = [d for d in DATASETS if len(R[d][kv]) and len(R[d][kt])]
            q = {d: fsq(R[d][kv]) for d in ok}
            for b in ok:
                if kind == "dataset":
                    scaled.append((b, s, np.sort(R[b][kt] / q[b])))
                for a in ok:
                    if a != b:
                        pairs.append(pair(kind, a, b, q[a], q[b], R[b][kt], s))
        # conditions within a laboratory dataset: validation cells -> test cells
        for d, (f, names) in cond.items():
            x = R[d]
            g = {p: np.array([f(str(u)) for u in x[c]], dtype=object) for p, c in (("rv", "cv"), ("rt", "ct"))}
            if any((g[p] == n).sum() == 0 for p in g for n in names):
                continue
            q = {n: fsq(x["rv"][g["rv"] == n]) for n in names}
            for b in names:
                a = names[1 - names.index(b)]
                pairs.append(pair("condition", f"{d}:{a}", f"{d}:{b}", q[a], q[b], x["rt"][g["rt"] == b], s))
        # field
        F = field_arrays(s, "field")
        q = {d: fsq(F["val"][d]) for d in FIELD}
        for b in FIELD:
            scaled.append((b, s, np.sort(F["test"][b] / q[b])))
            a = FIELD[1 - FIELD.index(b)]
            pairs.append(pair("field", a, b, q[a], q[b], F["test"][b], s))
        if s == 42:
            L = field_arrays(s, "lab")
            ql = {d: fsq(R[d]["rv"]) for d in DATASETS}
            qe = {d: fsq(L["val"][d]) for d in FIELD}
            for e in FIELD:
                for d in DATASETS:
                    pairs.append(pair("field", d, e, ql[d], qe[e], L["test"][e], s))
                    pairs.append(pair("field", e, d, qe[e], ql[d], R[d]["rt"], s))
    # charging current and cell temperature within one manufacturer (field model)
    for d, k, s, v, t in field_conditions():
        for a in ("low", "high"):
            b = "high" if a == "low" else "low"
            pairs.append(pair("condition", f"{d}:{k}:{a}", f"{d}:{k}:{b}", fsq(v[a]), fsq(v[b]), t[b], s))
    # left-out datasets
    main = load(files(42)[0])
    for f in sorted(glob.glob(f"{O}/transfer_*_seed*.npz")):
        m = re.search(r"transfer_([A-Za-z]+)_seed(\d+)", f)
        if f"transfer_da_" in f or m is None:
            continue
        z, d = load(f), m[1]
        cells = {p: np.unique(main[f"cell_{p}"][main[f"lab_{p}"] == d]) for p in ("val", "test")}
        r, rv = np.abs(z["y"] - z["source"]), np.abs(z["y_v"] - z["source_v"])
        qo, qs = fsq(r[np.isin(z["cell"], cells["val"])]), fsq(rv)
        pairs.append(pair("unseen", "others", d, qs, qo, r[np.isin(z["cell"], cells["test"])], int(m[2])))
    return pairs, scaled


def field_conditions():
    """(manufacturer, variable, split, {class: val errors}, {class: test errors}), as in charging_sensitivity.field."""
    import pandas as pd
    import evbattery_loader
    import field_preprocessing
    import preprocessing
    ev = field_preprocessing.load_events()
    rows = evbattery_loader.build_rows()
    key = (rows.groupby(["vehicle", "charge_segment"])["mileage"].median().reset_index()
           .sort_values(["vehicle", "mileage", "charge_segment"]))
    key["cycle"] = key.groupby("vehicle").cumcount() + 1
    cond = pd.read_csv(os.path.join(C, "field_event_conditions.csv"))
    key = key.merge(cond[["vehicle", "charge_segment", "current_a", "temp_c"]], on=["vehicle", "charge_segment"], how="left")
    assert len(key) == len(ev)
    df = preprocessing.add_soh(ev).merge(key[["vehicle", "cycle", "current_a", "temp_c"]],
                                         left_on=["cell_id", "cycle"], right_on=["vehicle", "cycle"], how="left")
    w, names = config.INPUT_WINDOW, ["current_a", "temp_c"]
    med = {d: {k: float(df.loc[df.dataset == d, k].median()) for k in names} for d in FIELD}
    cur = {c: g.sort_values("cycle")[names].to_numpy()[w:] for c, g in df.groupby("cell_id")}
    for s in SPLITS:
        sfx = "" if s == 42 else f"_split{s}"
        std = load(f"{C}/field_processed{sfx}.npz")["soh_std"].item()
        arr = {}
        for p in ("val", "test"):
            z = load(f"{O}/field{sfx}_{p}.npz")
            cell, r = z[f"cell_{p}"], np.abs(z[f"y_{p}"] - z["mean_pred"])
            x = np.concatenate([cur[c] for c in dict.fromkeys(cell)])
            assert len(x) == len(r)
            arr[p] = (r, z[f"lab_{p}"], x)
        for d in FIELD:
            for j, k in enumerate(names):
                part = {p: {h: arr[p][0][(arr[p][1] == d) & ((arr[p][2][:, j] > med[d][k]) == (h == "high"))] * std[d]
                            for h in ("low", "high")} for p in arr}
                yield d, k, s, part["val"], part["test"]


def base(name):
    return name.split(":")[0]


def law(scaled, exclude):
    """G without the group `exclude`: mean over groups of the mean over splits of the scaled-error CDF."""
    by = {}
    for g, s, e in scaled:
        if g != exclude:
            by.setdefault(g, []).append(e)

    def G(x):
        x = np.atleast_1d(x)
        return 100 * np.mean([np.mean([np.searchsorted(e, x, side="right") / len(e) for e in es], 0)
                              for es in by.values()], 0)
    return G


def r2(y, p):
    return 1 - float(np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def fit_summary(pairs):
    y = np.array([p["coverage"] for p in pairs])
    p = np.array([p["predicted"] for p in pairs])
    lr = np.log2([p["ratio"] for p in pairs])
    return {"n": len(pairs), "mae_law": float(np.mean(np.abs(y - p))), "r2_law": r2(y, p),
            "mae_nominal": float(np.mean(np.abs(y - 90))), "spearman": float(spearmanr(lr, y)[0]),
            "share_within_10": 100 * float(np.mean(np.abs(y - p) <= 10)),
            "coverage_min": float(y.min()), "coverage_max": float(y.max())}


def noise_table():
    """Validation-window history noise and own quantile of every group, mean over splits (points of SOH)."""
    out = {}
    for s in SPLITS:
        z = load(files(s)[0])
        std, R = z["soh_std"].item(), residuals(s)
        for d in DATASETS:
            m = z["lab_val"] == d
            if m.any():
                st = np.abs(np.diff(z["X_val"][m][:, :, 0] * std[d], axis=1))
                out.setdefault(d, []).append((100 * float(np.median(st)), 100 * float(np.mean(st)),
                                              100 * fsq(R[d]["rv"]), 100 * fsq(R[d]["pv"])))
        sfx = "" if s == 42 else f"_split{s}"
        z = load(f"{C}/field_processed{sfx}.npz")
        std, F = z["soh_std"].item(), field_arrays(s, "field")
        for d in FIELD:
            m = z["lab_val"] == d
            X = z["X_val"][m][:, :, 0] * std[d]
            st = np.abs(np.diff(X, axis=1))
            pv = np.abs(z["y_val"][m] * std[d] - X[:, -1])
            out.setdefault(d, []).append((100 * float(np.median(st)), 100 * float(np.mean(st)),
                                          100 * fsq(F["val"][d]), 100 * fsq(pv)))
    return {d: dict(zip(("median_step", "mean_step", "q_model", "q_persistence"), np.mean(v, 0).tolist()))
            for d, v in out.items()}


def scale_source(tab):
    d = list(tab)
    out = {}
    for pred in ("median_step", "mean_step"):
        x = np.log([tab[k][pred] for k in d])
        for tgt in ("q_model", "q_persistence"):
            y = np.log([tab[k][tgt] for k in d])
            b = np.polyfit(x, y, 1)
            loo = []
            for i in range(len(d)):
                j = np.arange(len(d)) != i
                loo.append(np.polyval(np.polyfit(x[j], y[j], 1), x[i]) - y[i])
            out[f"{pred}->{tgt}"] = {"spearman": float(spearmanr(x, y)[0]), "slope": float(b[0]), "r2": r2(y, np.polyval(b, x)),
                                     "loo_factor": float(np.exp(np.mean(np.abs(loo)))),
                                     "loo_factor_max": float(np.exp(np.max(np.abs(loo))))}
    y, z = np.log([tab[k]["q_model"] for k in d]), np.log([tab[k]["q_persistence"] for k in d])
    out["q_persistence->q_model"] = {"spearman": float(spearmanr(y, z)[0]), "r2": r2(y, np.polyval(np.polyfit(z, y, 1), z))}
    return out


def main():
    pairs, scaled = collect()
    laws = {}
    for p in pairs:
        g = base(p["target"])
        if g not in laws:
            laws[g] = law(scaled, g)
        p["predicted"] = float(laws[g](p["ratio"])[0])
    kinds = ("dataset", "predictor", "unseen", "condition", "field")
    summary = {k: fit_summary([p for p in pairs if p["kind"] == k]) for k in kinds}
    summary["all_model"] = fit_summary([p for p in pairs if p["kind"] != "predictor"])
    # targets with more than one test cell per split (without Oxford and NASA)
    summary["two_cells"] = fit_summary([p for p in pairs if p["kind"] != "predictor" and base(p["target"]) not in
                                        ("Oxford", "NASA")])
    nodiag = [p for p in pairs if p["kind"] == "dataset"]
    # the 7x7 transfer matrix of the main model, mean over splits (diagonal: own cells)
    mat = {a: {b: None for b in DATASETS} for a in DATASETS}
    for a in DATASETS:
        for b in DATASETS:
            v = ([p["coverage"] for p in nodiag if p["source"] == a and p["target"] == b] if a != b else
                 [p["own_coverage"] for p in nodiag if p["target"] == b and p["source"] == next(x for x in DATASETS if x != b)])
            mat[a][b] = float(np.mean(v))
    L, R = field_arrays(42, "lab"), residuals(42)
    qa = {**{d: fsq(R[d]["rv"]) for d in DATASETS}, **{e: fsq(L["val"][e]) for e in FIELD}}
    tst = {**{d: R[d]["rt"] for d in DATASETS}, **{e: L["test"][e] for e in FIELD}}
    nine = DATASETS + FIELD
    # laboratory block: mean over splits; rows and columns of the field: main split, laboratory model
    mat9 = {a: {b: mat[a][b] if a in mat and b in mat else cover(tst[b], qa[a]) for b in nine} for a in nine}
    gx = np.round(np.exp(np.linspace(np.log(0.02), np.log(50), 161)), 5)
    curve = law(scaled, None)
    near = [p for p in pairs if p["kind"] != "predictor" and 0.8 <= p["ratio"] <= 1.25]
    low = [p for p in pairs if p["kind"] != "predictor" and p["ratio"] < 0.5]
    high = [p for p in pairs if p["kind"] != "predictor" and p["ratio"] > 2]
    tab = noise_table()
    rng = lambda v: {"n": len(v), "median": float(np.median([p["coverage"] for p in v])),  # noqa: E731
                     "p10": float(np.percentile([p["coverage"] for p in v], 10)),
                     "p90": float(np.percentile([p["coverage"] for p in v], 90))}
    out = {"summary": summary, "matrix": mat, "matrix9": mat9, "curve": {"x": gx.tolist(), "G": curve(gx).tolist(),
           "at": {str(x): float(curve(x)[0]) for x in (0.1, 0.25, 0.5, 0.8, 1.0, 1.25, 2.0, 4.0)}},
           "ratio_within_25pct": rng(near), "ratio_below_half": rng(low), "ratio_above_two": rng(high),
           "scale_table": tab, "scale_source": scale_source(tab), "pairs": pairs}
    with open(os.path.join(O, "transfer_law.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    for k, v in summary.items():
        print(f"{k:10s}", {a: round(b, 2) for a, b in v.items()})
    print("curve", out["curve"]["at"])
    print("near", out["ratio_within_25pct"], "\nlow", out["ratio_below_half"], "\nhigh", out["ratio_above_two"])
    for a in DATASETS:
        print(f"{a:7s}", " ".join(f"{mat[a][b]:6.1f}" for b in DATASETS))
    for d, v in tab.items():
        print(d, {k: round(x, 3) for k, x in v.items()})
    print(json.dumps(out["scale_source"], indent=0))


if __name__ == "__main__":
    main()
