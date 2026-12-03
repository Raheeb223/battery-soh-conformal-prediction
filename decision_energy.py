"""
Operational consequences of the interval for replacement and derating, in energy-service terms (round 10).

decision_consequences.py scores the two threshold decisions (derate at SOH 85%, replace at 80%) in counts of
forecasts. This script scores the same decisions, with the same populations, the same half-widths and the
same smoothed "true" SOH, in terms of the capacity a cell delivers: a simulation on the measured capacity
trajectories, not a measured energy saving and not a cost model.

Capacity throughput is counted in equivalent full cycles of the cell's reference capacity (EFC): a recorded
cycle at SOH s, recorded dc cycles after the previous record, contributes s * dc. At a fixed mean discharge
voltage EFC is proportional to the energy delivered; no voltage, price or degradation cost is modelled.
All quantities are over the forecast period of each cell (from its first forecast, cycle 21 of its record),
which is the same for every way of setting the interval.

A battery-management system acts at the first forecast whose lower bound forecast - q is at or below the
threshold T. For each threshold and way of setting q:
  missed            : share of forecasts with true SOH <= T and lower bound > T (as decision_consequences.py);
  late cells        : share of the cells that cross T whose action comes after the true crossing, or never;
  exposure          : EFC delivered below T before the action, per crossing cell (late operation);
  service lost      : EFC between the action and the true crossing, as a share of the EFC the cell delivers
                      from its first forecast to its true crossing (premature replacement of a crossing cell);
  healthy retired   : share of the cells that never cross T that are nonetheless acted on;
  healthy lost      : for those, the share of their recorded EFC after the action;
  width             : mean full interval width 2q in SOH points.
Each population's metrics come with a 95% whole-cell bootstrap interval (B resamples of its cells); the
summary is the equal-weight mean over populations with at least MIN_CROSS crossing cells, with its interval
from the same resamples (populations resampled independently).

Ways of setting q (as decision_consequences.py): point; pooled conformal fixed (pooled_fixed) and updated
online (pooled_track); the label-free roughness start fixed (noise_fixed) and updated online (noise_track,
the method of the paper); and the quantile of the population's own other cells (own_cells: needs their
labels; the ideal reference).

Output: outputs/decision_energy.json
Run:    python decision_energy.py     (CPU; after decision_consequences.py's inputs exist)
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd

import config
from decision_consequences import METHODS, MIN_CROSS, THRESHOLDS, half_widths, smoothed
from interval_metrics import fsq, load
from label_free_transfer import fit
from noise_start_online import first_noise_by_cell

O = config.OUTPUT_DIR
B = 1000
WINDOW = 20
KEYS = ("missed", "late_cells", "exposure_efc", "service_lost", "healthy_retired", "healthy_lost", "width")


def cell_records(y, pred, cyc, q, T):
    """Per cell: the sums each metric is built from (so a bootstrap is a resample of these rows)."""
    rows = []
    for c, qc in q.items():
        yc, pc, cc = y[c], pred[c], cyc[c]
        dc = np.diff(np.concatenate([[cc[0] - 1], cc]))
        efc = np.cumsum(yc * dc)                       # EFC delivered up to and including each forecast
        ys = smoothed(yc)
        low = pc - qc
        below = ys <= T
        act = np.flatnonzero(low <= T)
        a = int(act[0]) if len(act) else None
        r = {"miss_n": int(np.sum(below & (low > T))), "below_n": int(below.sum()),
             "width_sum": float(np.sum(2 * qc)) * 100, "n": len(qc), "cross": bool(below.any())}
        if r["cross"]:
            e = int(np.flatnonzero(below)[0])
            r["late"] = a is None or a > e
            end = len(yc) - 1 if a is None else a
            r["exposure"] = float(efc[end] - efc[e]) if r["late"] else 0.0
            r["lost"] = 0.0 if r["late"] else 100.0 * float(efc[e] - efc[a]) / float(efc[e])
        else:
            r["retired"] = a is not None
            r["hlost"] = 100.0 * float(efc[-1] - efc[a]) / float(efc[-1]) if a is not None else 0.0
        rows.append(r)
    return rows


def metrics(rows):
    cr = [r for r in rows if r["cross"]]
    he = [r for r in rows if not r["cross"]]
    bn = sum(r["below_n"] for r in rows)
    return {"n_cross": len(cr), "n_healthy": len(he),
            "missed": 100.0 * sum(r["miss_n"] for r in rows) / bn if bn else None,
            "late_cells": 100.0 * float(np.mean([r["late"] for r in cr])) if cr else None,
            "exposure_efc": float(np.mean([r["exposure"] for r in cr])) if cr else None,
            "service_lost": float(np.mean([r["lost"] for r in cr])) if cr else None,
            "healthy_retired": 100.0 * float(np.mean([r["retired"] for r in he])) if he else None,
            "healthy_lost": float(np.mean([r["hlost"] for r in he])) if he else None,
            "width": sum(r["width_sum"] for r in rows) / sum(r["n"] for r in rows)}


def by_cell(y, pred, cell, cyc):
    cells = list(dict.fromkeys(cell))
    return cells, *({c: a[cell == c] for c in cells} for a in (y, pred, cyc))


def population(runs):
    """runs: list (seeds) of (y, pred, cell, cyc, q0, q_start, q_own). Returns per threshold and method the
    per-seed cell rows (the cells are the same in every seed)."""
    out = {t: {m: [] for m in METHODS} for t in THRESHOLDS}
    for y, pred, cell, cyc, q0, qs, qo in runs:
        y, pred = np.asarray(y, np.float64), np.asarray(pred, np.float64)
        q = half_widths(np.abs(y - pred), cell, q0, qs, qo)
        cells, yc, pc, cc = by_cell(y, pred, cell, cyc)
        for t, T in THRESHOLDS.items():
            for m in METHODS:
                out[t][m].append(cell_records(yc, pc, cc, {c: q[m][c] for c in cells}, T))
    return out


def seed_mean(rows_by_seed, idx=None):
    """Mean over seeds of the metrics of the (resampled) cells idx."""
    ms = [metrics(r if idx is None else [r[i] for i in idx]) for r in rows_by_seed]
    return {k: (None if any(m[k] is None for m in ms) else float(np.mean([m[k] for m in ms])))
            for k in ms[0]}


def cycles_by_cell():
    df = pd.read_pickle(os.path.join(config.CACHE_DIR, "soh_table.pkl")).sort_values(["cell_id", "cycle"])
    return {c: g["cycle"].to_numpy()[WINDOW:] for c, g in df.groupby("cell_id")}


def laboratory(noise, cyc_of):
    runs = {}
    for f in sorted(glob.glob(f"{O}/transfer_*_seed*.npz")):
        m = re.search(r"transfer_([A-Za-z]+)_seed(\d+)", os.path.basename(f))
        if m is None or os.path.basename(f).startswith("transfer_da_"):
            continue
        z = load(f)
        y, pred, cell = z["y"], z["source"], z["cell"]
        cyc = np.empty(len(y))
        for c in np.unique(cell):
            k = cell == c
            assert k.sum() == len(cyc_of[c])
            cyc[k] = cyc_of[c]
        rs, lab_v, cell_v = np.abs(z["y_v"] - z["source_v"]), z["lab_v"], z["cell_v"]
        groups = list(np.unique(lab_v))
        nz = np.array([np.mean([noise[c] for c in np.unique(cell_v[lab_v == g])]) for g in groups])
        coef, margin = fit(nz, np.array([fsq(rs[lab_v == g]) for g in groups]))
        cells = list(dict.fromkeys(cell))
        q_start = {c: margin * float(np.exp(np.polyval(coef, np.log(noise[c])))) for c in cells}
        r = np.abs(y - pred)
        q_own = {c: fsq(r[cell != c]) for c in cells} if len(cells) > 1 else {c: fsq(r) for c in cells}
        runs.setdefault(m[1], []).append((y, pred, cell, cyc, fsq(rs), q_start, q_own))
    return {d: population(v) for d, v in runs.items()}


def external(pred_file, result_file):
    P = dict(np.load(os.path.join(O, pred_file), allow_pickle=True))
    x0 = json.load(open(os.path.join(O, result_file)))["runs"][0]
    law = json.load(open(os.path.join(O, "label_free_law_frozen.json")))
    cells = np.unique(P["cell"])
    test0 = np.random.default_rng(0).permutation(cells)[len(cells) // 2:]   # split 0, as decision_consequences.py
    k = np.isin(P["cell"], test0)
    order = np.lexsort((P["cycle"][k], P["cell"][k]))
    y, pred, cell, cyc = (P[n][k][order] for n in ("y", "pred", "cell", "cycle"))
    return population([(y, pred, cell, cyc.astype(float), x0["q_pooled"], x0["q_label_free"] * law["guard_margin"],
                        x0["q_own"])])


def summarise(per, rng):
    out, boot = {"per_population": {}}, {}
    for d, P in per.items():
        out["per_population"][d] = {}
        for t in THRESHOLDS:
            out["per_population"][d][t] = {}
            n = len(P[t]["point"][0])
            idx = [rng.integers(0, n, n) for _ in range(B)]
            for m in METHODS:
                est = seed_mean(P[t][m])
                bs = [seed_mean(P[t][m], i) for i in idx]
                boot[(d, t, m)] = bs
                est["ci"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                             for k in KEYS if None not in (v := [b[k] for b in bs])}
                out["per_population"][d][t][m] = est
    for t in THRESHOLDS:
        use = [d for d in per if out["per_population"][d][t]["noise_track"]["n_cross"] >= MIN_CROSS]
        out[t] = {"populations": use}
        for m in METHODS:
            s = {}
            for k in KEYS:
                v = [out["per_population"][d][t][m][k] for d in use]
                if None in v or not v:
                    s[k] = None
                    continue
                s[k] = float(np.mean(v))
                s[k + "_max"] = float(np.max(v))
                bv = [np.mean([boot[(d, t, m)][b][k] for d in use]) for b in range(B)
                      if all(boot[(d, t, m)][b][k] is not None for d in use)]
                s[k + "_ci"] = [float(np.percentile(bv, 2.5)), float(np.percentile(bv, 97.5))]
            out[t][m] = s
    return out


def main():
    rng = np.random.default_rng(0)
    lab = laboratory(first_noise_by_cell(), cycles_by_cell())
    ext = {"HUST": external("external_hust_predictions.npz", "external_validation.json"),
           "Tongji": external("external_tongji_predictions.npz", "external_validation_tongji.json")}
    out = {"thresholds": THRESHOLDS, "min_cross": MIN_CROSS, "bootstrap": B, "unit": "EFC of reference capacity",
           "laboratory": summarise(lab, rng), "external": summarise(ext, rng)}
    with open(os.path.join(O, "decision_energy.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    f = lambda x: "   -  " if x is None else f"{x:6.2f}"  # noqa: E731
    for g in ("laboratory", "external"):
        for t in THRESHOLDS:
            print(f"\n{g} {t} {out[g][t]['populations']}")
            for m in METHODS:
                s = out[g][t][m]
                print(f"  {m:13s}" + "".join(f" {k[:9]} {f(s[k])}" for k in KEYS))


if __name__ == "__main__":
    main()
