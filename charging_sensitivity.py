"""
Is a calibration quantile still valid when the charging (or use) condition changes?

Laboratory. The held-out cells (validation and test) of every cell-level split are divided by condition
and the main model of that split, which has not been trained on any of them, is used:
  MIT   : mean C-rate from 0 to 80% SOC of the fast-charging policy, lower quartile of cells / the rest (half of the policies share one rate);
  XJTU  : constant-current charging at 2C / 3C (batches with a fixed discharge protocol only, 1 and 2);
  BIT   : fixed-current / arbitrary-use profiles.
Calibrating on condition A and testing on B (A != B) uses all held-out cells of A and B; A on A is
leave-one-cell-out. Results are averaged over the splits in which both conditions have >= 2 cells.

Field. The charging events of the validation vehicles are divided at the median charging current of the
manufacturer (from the raw charging records); the field model of each vehicle-level split is
calibrated on the events of one current class and tested on the other in the test vehicles.

Coverage (%), width (SOH percentage points); the target is 90%.

Requires: outputs/charging_metadata.json, cache/field_event_conditions.csv (charging_metadata.py)
Output:   outputs/charging_sensitivity.json
Run:      python charging_sensitivity.py
"""
import json
import os
import re

import numpy as np
import pandas as pd

import config
import field_preprocessing
import preprocessing
from interval_metrics import SPLITS, fsq, load, residuals


def conditions():
    with open(os.path.join(config.OUTPUT_DIR, "charging_metadata.json")) as fh:
        meta = json.load(fh)
    rate = {k: v["mean_c_rate"] for k, v in meta["MIT"].items() if v["mean_c_rate"] is not None}
    med = float(np.percentile(list(rate.values()), 25))   # half of the policies have the same rate, 4.8C
    xj = {}
    for k, v in meta["XJTU"].items():
        m = re.search(r"Batch-(\d)", k)
        xj.setdefault(m[1], []).append(v["charge_c_rate"])

    def mit(c):
        return None if c not in rate else ("slow" if rate[c] <= med else "fast")

    def xjtu(c):
        return {"1": "2C", "2": "3C"}.get(re.search(r"Batch-(\d)", c)[1])

    def bit(c):
        return "fixed" if c.endswith("fixed") else "arbitrary"
    info = {"MIT_c_rate_split": med, "MIT_n_rate": len(rate), "MIT_n_unparsed": len(meta["MIT"]) - len(rate),
            "MIT_c_rate_quartiles": [float(q) for q in np.percentile(list(rate.values()), [0, 25, 50, 75, 100])],
            "XJTU_charge_c_rate_by_batch": {k: [float(min(v)), float(max(v))] for k, v in xj.items()}}
    return {"MIT": (mit, ("slow", "fast")), "XJTU": (xjtu, ("2C", "3C")), "BIT": (bit, ("fixed", "arbitrary"))}, info


def lab(cond):
    out = {}
    for d, (f, names) in cond.items():
        acc = {}
        for s in SPLITS:
            x = residuals(s)[d]
            r, c = np.concatenate([x["rv"], x["rt"]]), np.concatenate([x["cv"], x["ct"]])
            lab_c = {u: f(str(u)) for u in np.unique(c)}
            g = {n: [u for u in lab_c if lab_c[u] == n] for n in names}
            if min(len(v) for v in g.values()) < 2:
                continue
            acc.setdefault("n_cells", []).append([len(g[n]) for n in names])
            for a in names:
                ra = r[np.isin(c, g[a])]
                for b in names:
                    if a != b:
                        rb, q = r[np.isin(c, g[b])], fsq(ra)
                        cov, w = np.mean(rb <= q), q
                    else:
                        hit, n, qs = 0, 0, []
                        for u in g[a]:
                            q = fsq(r[np.isin(c, [k for k in g[a] if k != u])])
                            e = r[c == u]
                            hit, n = hit + np.sum(e <= q), n + len(e)
                            qs.append(q)
                        cov, w = hit / n, np.mean(qs)
                    acc.setdefault(f"{a}->{b}", []).append((100 * float(cov), 200 * float(w)))
        if acc:
            out[d] = {"n_splits": len(acc["n_cells"]), "mean_cells": np.mean(acc["n_cells"], 0).tolist(),
                      **{k: {"coverage": float(np.mean([v[0] for v in x])), "min": min(v[0] for v in x),
                             "max": max(v[0] for v in x), "width": float(np.mean([v[1] for v in x]))}
                         for k, x in acc.items() if k != "n_cells"}}
    return out


def field():
    ev = field_preprocessing.load_events()
    import evbattery_loader
    rows = evbattery_loader.build_rows()
    key = (rows.groupby(["vehicle", "charge_segment"])["mileage"].median().reset_index()
           .sort_values(["vehicle", "mileage", "charge_segment"]))
    key["cycle"] = key.groupby("vehicle").cumcount() + 1
    cond = pd.read_csv(os.path.join(config.CACHE_DIR, "field_event_conditions.csv"))
    key = key.merge(cond[["vehicle", "charge_segment", "current_a", "temp_c"]], on=["vehicle", "charge_segment"], how="left")
    assert len(key) == len(ev)
    df = preprocessing.add_soh(ev).merge(key[["vehicle", "cycle", "current_a", "temp_c"]],
                                         left_on=["cell_id", "cycle"], right_on=["vehicle", "cycle"], how="left")
    assert df["current_a"].notna().all()
    w, acc = config.INPUT_WINDOW, {}
    med = {d: {k: float(df.loc[df.dataset == d, k].median()) for k in ("current_a", "temp_c")} for d in ("EV1", "EV2")}
    cur = {c: g.sort_values("cycle")[["current_a", "temp_c"]].to_numpy()[w:] for c, g in df.groupby("cell_id")}
    for s in SPLITS:
        sfx = "" if s == 42 else f"_split{s}"
        std = load(f"{config.CACHE_DIR}/field_processed{sfx}.npz")["soh_std"].item()
        arr = {}
        for p in ("val", "test"):
            z = load(f"{config.OUTPUT_DIR}/field{sfx}_{p}.npz")
            cell, r = z[f"cell_{p}"], np.abs(z[f"y_{p}"] - z["mean_pred"])
            x = np.zeros((len(r), 2))
            for c in np.unique(cell):
                i = np.where(cell == c)[0]
                assert len(i) == len(cur[c]) and np.all(np.diff(i) == 1), c
                x[i] = cur[c]
            arr[p] = (r, z[f"lab_{p}"], x)
        for d in ("EV1", "EV2"):
            for j, k in enumerate(("current_a", "temp_c")):
                part = {p: {h: arr[p][0][(arr[p][1] == d) & ((arr[p][2][:, j] > med[d][k]) == (h == "high"))] * std[d]
                            for h in ("low", "high")} for p in arr}
                for a in ("low", "high"):
                    for b in ("low", "high"):
                        q = fsq(part["val"][a])
                        acc.setdefault(d, {}).setdefault(k, {}).setdefault(f"{a}->{b}", []).append(
                            (100 * float(np.mean(part["test"][b] <= q)), 200 * q))
    res = {d: {k: {m: {"coverage": float(np.mean([v[0] for v in x])), "min": min(v[0] for v in x),
                       "max": max(v[0] for v in x), "width": float(np.mean([v[1] for v in x]))}
                   for m, x in t.items()} for k, t in by.items()} for d, by in acc.items()}
    q = {d: {k: [float(z) for z in np.percentile(df.loc[df.dataset == d, k], [0, 10, 25, 50, 75, 90, 100])]
             for k in ("current_a", "temp_c")} for d in ("EV1", "EV2")}
    return {"median": med, "percentiles_0_10_25_50_75_90_100": q, "results": res}


if __name__ == "__main__":
    cond, info = conditions()
    out = {"info": info, "lab": lab(cond), "field": field()}
    with open(os.path.join(config.OUTPUT_DIR, "charging_sensitivity.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))
