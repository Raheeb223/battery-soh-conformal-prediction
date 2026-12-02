"""
What unreliable intervals cost in battery-management decisions.

Two threshold decisions are scored on the SOH forecasts of cells from a population the model was not
trained on: derating at SOH 85% and replacement (end of life) at SOH 80%. A battery-management system
that takes the interval at face value acts on its lower bound L_t = forecast_t - q_t: it derates or
retires a cell at the first forecast with L_t <= T. The forecast is one cycle ahead, one per recorded
cycle, so counts of forecasts are counts of recorded cycles. The true state of a cell at a forecast is its
measured SOH smoothed by a centred running median over SMOOTH recorded cycles, so that a single-cycle
measurement spike does not count as crossing a threshold (the crossing is the first forecast whose smoothed
SOH is at or below T).

For each threshold T and each way of setting the half-width q:
  missed       : share of the forecasts whose true SOH is at or below T while L_t > T (the interval
                 says the cell is safely above the threshold when it is not); the safety-relevant error;
  late cells   : share of the cells that reach T whose first action comes after the first true
                 crossing (or never), and the median delay in recorded cycles of those late cells;
  early        : for the cells acted on in time, the median share of the cell's forecasts before its
                 true crossing that are given up by acting early (service life lost to a wide interval);
  healthy hit  : share of the cells that never reach T that are nonetheless derated or retired.

Ways of setting q (as in noise_start_online.py and external_validation.py):
  point        : q = 0, the point forecast alone;
  pooled_fixed : the pooled laboratory quantile of the source datasets, fixed;
  pooled_track : online tracking started from that quantile;
  noise_fixed  : the label-free noise start (with its guard margin), fixed;
  noise_track  : online tracking started from the noise start (the method of the paper);
  own_cells    : the quantile of the other cells of the same population (needs their labels; reference).

Populations: the seven laboratory datasets, each left out of training (lodo_transfer.py models, three
seeds, averaged), and the two external datasets (HUST, Tongji; the test cells of split 0, as in the
online protocol of external_validation.py). A population enters a threshold only if at least
MIN_CROSS of its cells reach that threshold.

Output: outputs/decision_consequences.json
Run:    python decision_consequences.py      (CPU; after noise_start_online.py and external_validation.py)
"""
import glob
import json
import os
import re

import numpy as np

import config
from interval_metrics import fsq, load
from label_free_transfer import fit
from noise_start_online import first_noise_by_cell
from online_calibration import run_cell

O = config.OUTPUT_DIR
THRESHOLDS = {"derate_85": 0.85, "replace_80": 0.80}
MIN_CROSS = 5
SMOOTH = 5


def smoothed(y):
    """Centred running median over SMOOTH values (shorter at the ends)."""
    h = SMOOTH // 2
    return np.array([np.median(y[max(0, i - h):i + h + 1]) for i in range(len(y))])
METHODS = ("point", "pooled_fixed", "pooled_track", "noise_fixed", "noise_track", "own_cells")


def half_widths(err, cell, q0, q_start, q_own):
    """{method: {cell: half-width per forecast}} for errors err in time order within each cell."""
    cells = list(dict.fromkeys(cell))
    s = {c: err[cell == c] for c in cells}
    qs = q_start if isinstance(q_start, dict) else {c: q_start for c in cells}
    qo = q_own if isinstance(q_own, dict) else {c: q_own for c in cells}
    return {"point": {c: np.zeros(len(s[c])) for c in cells},
            "pooled_fixed": {c: np.full(len(s[c]), q0) for c in cells},
            "pooled_track": {c: run_cell(s[c], q0)["tracking"] for c in cells},
            "noise_fixed": {c: np.full(len(s[c]), qs[c]) for c in cells},
            "noise_track": {c: run_cell(s[c], qs[c])["tracking"] for c in cells},
            "own_cells": {c: np.full(len(s[c]), qo[c]) for c in cells}}


def score(y, pred, cell, q, T):
    """Decision metrics at threshold T for one population; q = {cell: half-widths}."""
    missed_n = missed_d = 0
    late, delay, lost, healthy = [], [], [], []
    for c, qc in q.items():
        k = cell == c
        yc, low = smoothed(y[k]), pred[k] - qc
        below = yc <= T
        missed_n += int(np.sum(below & (low > T)))
        missed_d += int(below.sum())
        act = np.flatnonzero(low <= T)
        a = int(act[0]) if len(act) else None
        if below.any():
            e = int(np.flatnonzero(below)[0])
            if a is None or a > e:
                late.append(1.0)
                delay.append((len(yc) if a is None else a) - e)
            else:
                late.append(0.0)
                lost.append(100.0 * (e - a) / max(e, 1))
        else:
            healthy.append(float(a is not None))
    return {"n_cross": len(late), "n_healthy": len(healthy),
            "missed": 100.0 * missed_n / missed_d if missed_d else None,
            "late_cells": 100.0 * float(np.mean(late)) if late else None,
            "median_delay": float(np.median(delay)) if delay else 0.0,
            "early_life_lost": float(np.median(lost)) if lost else None,
            "healthy_hit": 100.0 * float(np.mean(healthy)) if healthy else None}


def population(y, pred, cell, q0, q_start, q_own):
    # compare with the thresholds in double precision: stored SOH values of exactly 0.80 or 0.85 (float32)
    # must not count as at or below the threshold through rounding
    y, pred = np.asarray(y, np.float64), np.asarray(pred, np.float64)
    q = half_widths(np.abs(y - pred), cell, q0, q_start, q_own)
    return {t: {m: score(y, pred, cell, q[m], T) for m in METHODS} for t, T in THRESHOLDS.items()}


def mean_runs(runs):
    """Average the metrics of several seeds (None stays None if any run is None)."""
    out = {}
    for t in THRESHOLDS:
        out[t] = {}
        for m in METHODS:
            out[t][m] = {}
            for k in runs[0][t][m]:
                v = [r[t][m][k] for r in runs]
                out[t][m][k] = None if any(x is None for x in v) else float(np.mean(v))
    return out


def laboratory(noise):
    runs = {}
    for f in sorted(glob.glob(f"{O}/transfer_*_seed*.npz")):
        m = re.search(r"transfer_([A-Za-z]+)_seed(\d+)", os.path.basename(f))
        if m is None or os.path.basename(f).startswith("transfer_da_"):
            continue
        z = load(f)
        y, pred, cell = z["y"], z["source"], z["cell"]
        rs, lab_v, cell_v = np.abs(z["y_v"] - z["source_v"]), z["lab_v"], z["cell_v"]
        groups = list(np.unique(lab_v))
        nz = np.array([np.mean([noise[c] for c in np.unique(cell_v[lab_v == g])]) for g in groups])
        coef, margin = fit(nz, np.array([fsq(rs[lab_v == g]) for g in groups]))
        cells = list(dict.fromkeys(cell))
        q_start = {c: margin * float(np.exp(np.polyval(coef, np.log(noise[c])))) for c in cells}
        r = np.abs(y - pred)
        q_own = {c: fsq(r[cell != c]) for c in cells} if len(cells) > 1 else {c: fsq(r) for c in cells}
        runs.setdefault(m[1], []).append(population(y, pred, cell, fsq(rs), q_start, q_own))
    return {d: mean_runs(v) for d, v in runs.items()}


def external(pred_file, result_file):
    P = dict(np.load(os.path.join(O, pred_file), allow_pickle=True))
    res = json.load(open(os.path.join(O, result_file)))
    law = json.load(open(os.path.join(O, "label_free_law_frozen.json")))
    x0 = res["runs"][0]
    cells = np.unique(P["cell"])
    test0 = np.random.default_rng(0).permutation(cells)[len(cells) // 2:]   # split 0, as in external_validation.py
    k = np.isin(P["cell"], test0)
    # keep each cell's forecasts together and in time order
    order = np.lexsort((P["cycle"][k], P["cell"][k]))
    y, pred, cell = P["y"][k][order], P["pred"][k][order], P["cell"][k][order]
    return population(y, pred, cell, x0["q_pooled"], x0["q_label_free"] * law["guard_margin"], x0["q_own"])


def summary(per):
    """Equal-weight mean over the populations that have at least MIN_CROSS crossing cells."""
    out = {}
    for t in THRESHOLDS:
        use = [d for d in per if per[d][t]["noise_track"]["n_cross"] >= MIN_CROSS]
        out[t] = {"populations": use}
        for m in METHODS:
            out[t][m] = {}
            for key in ("missed", "late_cells", "median_delay", "early_life_lost", "healthy_hit"):
                v = [per[d][t][m][key] for d in use if per[d][t][m][key] is not None]
                out[t][m][key] = float(np.mean(v)) if v else None
                if key in ("missed", "late_cells", "median_delay") and v:
                    out[t][m][key + "_max"] = float(np.max(v))
    return out


def main():
    lab = laboratory(first_noise_by_cell())
    ext = {"HUST": external("external_hust_predictions.npz", "external_validation.json"),
           "Tongji": external("external_tongji_predictions.npz", "external_validation_tongji.json")}
    out = {"thresholds": THRESHOLDS, "min_cross": MIN_CROSS, "smooth": SMOOTH, "per_population": {**lab, **ext},
           "laboratory": summary(lab), "external": summary(ext)}
    with open(os.path.join(O, "decision_consequences.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    for grp in ("laboratory", "external"):
        for t in THRESHOLDS:
            s = out[grp][t]
            print(f"\n{grp} {t} ({', '.join(s['populations'])})")
            for m in METHODS:
                v = s[m]
                f = lambda x: "  -  " if x is None else f"{x:6.1f}"
                print(f"  {m:13s} missed {f(v['missed'])} (max {f(v.get('missed_max'))})  late {f(v['late_cells'])}"
                      f" (max {f(v.get('late_cells_max'))})  delay {f(v['median_delay'])}  life lost "
                      f"{f(v['early_life_lost'])}  healthy hit {f(v['healthy_hit'])}")
    for d, v in out["per_population"].items():
        print(d, {t: (v[t]["noise_track"]["n_cross"], v[t]["noise_track"]["n_healthy"]) for t in THRESHOLDS},
              {t: {m: round(v[t][m]["missed"], 1) if v[t][m]["missed"] is not None else None
                   for m in ("point", "pooled_fixed", "noise_track")} for t in THRESHOLDS})


if __name__ == "__main__":
    main()
