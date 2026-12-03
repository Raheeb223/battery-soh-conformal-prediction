"""Eighth review round: late measured SOH, and the delay-scaled update.

In a vehicle the measured SOH of a forecast is not known at the next forecast: it arrives late (a capacity
check is run days or weeks later) and rarely (only some forecasts are ever checked). Here the outcome of
forecast t is measured only if t + 1 is a multiple of `every`, and it is known only `late` forecasts after
the next one, so the update at forecast u uses the measured outcomes of forecasts up to u - 1 - late.
late = 0, every = 1 is the update of the paper (review_round3.track); every = k, late = 0 is the sparse update
of deployment_checks.track. Two step sizes:
  full   : eta, as in the paper;
  scaled : eta / (1 + late / every), so that the number of updates made before the first measured outcome
           can act on the half-width does not grow the total step (horizon_calibration.track with
           scaled=True is the same rule for a forecast h cycles ahead). At late = 0, every = 1 both are equal.
Nothing is tuned: the step of the scaled update is fixed by the delay alone.

A. Laboratory: the seven datasets left out of training (three seeds), from the protocol start (roughness at
   each cell's first window, with the margin), as in review_round6.py part B.
B. External: HUST and Tongji over the 20 random halves of external_validation.py, from the prespecified
   start, as in review_round6.py part C.
Per (late, every, step): coverage (mean over datasets or halves), worst dataset, interval score over own.

Output: outputs/review_round8.json
Run:    python review_round8.py      (CPU; after review_round6.py)
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd

import config
import review_baselines as RB
import review_round3 as R3
from interval_metrics import ALPHA, fsq, load
from lodo_transfer import source_split, windows
from online_calibration import W

O, C = config.OUTPUT_DIR, config.CACHE_DIR
ETA = 0.1
LATE = (0, 5, 10, 25, 50, 100)
EVERY = (1, 10)


def track_late(s, q0, every, late, scaled):
    eta = ETA / (1 + late / every) if scaled else ETA
    q, qt, seen = np.empty(len(s)), q0, []
    for t in range(len(s)):
        q[t] = qt
        j = t - late  # outcome of forecast j becomes known after forecast t
        if j >= 0 and (j + 1) % every == 0:
            seen.append(s[j])
            qt = max(0.0, qt + eta * max(seen[-W:]) * ((s[j] > qt) - ALPHA))
    return q


def grid():
    g = [("fixed", 0, 0, False)]
    for every in EVERY:
        for late in LATE:
            for scaled in (False, True):
                if late == 0 and scaled:
                    continue  # the same as the full step
                g.append((f"{'scaled' if scaled else 'full'}|{every}|{late}", every, late, scaled))
    return g


def evaluate(err, start, own):
    out = {}
    for name, every, late, scaled in grid():
        Q = {c: (np.full(len(e), start[c]) if name == "fixed" else track_late(e, start[c], every, late, scaled))
             for c, e in err.items()}
        out[name] = RB.evaluate(err, Q, own)
    return out


def laboratory(df):
    per = {}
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
        start = {c: margin * float(np.exp(np.polyval(coef, np.log(max(na_first[c], 1e-9))))) for c in cells}
        res = evaluate(err, start, own)
        c0 = max(cells, key=lambda c: len(err[c]))  # late 0, every 1 is the paper's update
        assert np.allclose(track_late(err[c0], start[c0], 1, 0, False), R3.track(err[c0], start[c0], ETA))
        for k, v in res.items():
            per.setdefault(d, {}).setdefault(k, []).append(v)
        print(f"[round8] {os.path.basename(f)}", flush=True)
    perd = {d: {k: RB.avg(v) for k, v in x.items()} for d, x in per.items()}
    summ = {}
    for k in perd[next(iter(perd))]:
        cov = [perd[d][k]["coverage"] for d in perd]
        summ[k] = {"coverage": float(np.mean(cov)), "min": float(np.min(cov)),
                   "n_at_least_90": int(sum(c >= 89.95 for c in cov)), "n": len(cov),
                   "is_over_own": float(np.exp(np.mean(np.log([perd[d][k]["is_over_own"] for d in perd])))),
                   "width_over_own": float(np.exp(np.mean(np.log([perd[d][k]["width_over_own"] for d in perd])))),
                   "worst": min(perd, key=lambda d: perd[d][k]["coverage"])}
    return {"summary": summ, "per_dataset": perd}


def external(pred_file, result_file):
    P = dict(np.load(os.path.join(O, pred_file), allow_pickle=True))
    xv = json.load(open(os.path.join(O, result_file)))
    law = json.load(open(os.path.join(O, "label_free_law_frozen.json")))
    margin = law["guard_margin"]
    r_all = np.abs(P["y"].astype(float) - P["pred"].astype(float))
    cells = np.unique(P["cell"])
    rng = np.random.default_rng(0)
    halves = []
    for x in xv["runs"]:
        perm = rng.permutation(cells)
        cal, test = perm[: len(perm) // 2], perm[len(perm) // 2:]
        assert abs(fsq(r_all[np.isin(P["cell"], cal)]) - x["q_own"]) < 1e-9, "halves differ from external_validation.py"
        k = np.isin(P["cell"], test)
        order = np.lexsort((P["cycle"][k], P["cell"][k]))
        r = r_all[k][order]
        cell = P["cell"][k][order]
        cs = list(dict.fromkeys(cell))
        err = RB.by_cell(r, cell, cs)
        own = {c: np.full(len(err[c]), x["q_own"]) for c in cs}
        start = {c: x["q_label_free"] * margin for c in cs}  # the prespecified start
        halves.append(evaluate(err, start, own))
    return {k: {"coverage": float(np.mean([h[k]["coverage"] for h in halves])),
                "min_half": float(np.min([h[k]["coverage"] for h in halves])),
                "is_over_own": float(np.mean([h[k]["is_over_own"] for h in halves]))} for k in halves[0]}


def main():
    r6 = json.load(open(os.path.join(O, "review_round6.json")))
    out = {"external": {"HUST": external("external_hust_predictions.npz", "external_validation.json"),
                        "Tongji": external("external_tongji_predictions.npz", "external_validation_tongji.json")}}
    for n, e in out["external"].items():  # late 0, every 1 reproduces the prespecified online row of round 6
        assert abs(e["full|1|0"]["coverage"] - r6["external"][n]["pre_guard|update"]["coverage"]) < 1e-9
        assert abs(e["full|10|0"]["coverage"] - r6["external"][n]["sparse|10"]["coverage"]) < 1e-9
    out["laboratory"] = laboratory(pd.read_pickle(os.path.join(C, "soh_table.pkl")))
    for n, e in out["external"].items():
        print(n, {k: round(v["coverage"], 1) for k, v in e.items()})
    for k, v in out["laboratory"]["summary"].items():
        print("lab", k, {a: (round(b, 2) if not isinstance(b, str) else b) for a, b in v.items()})
    with open(os.path.join(O, "review_round8.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
