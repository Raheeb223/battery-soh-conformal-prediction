"""
Can a transferred interval repair itself on the target, without any target calibration cell?

The forecasts are made one step ahead, so the measured SOH that scores a prediction arrives one step
later and is in any case needed as the next input. A cell's own past errors are therefore available in
deployment. Each test cell (vehicle) is run on its own, from its first window, starting from the
half-width transferred from other data (q0); nothing is shared between cells and no target cell is held
back for calibration.

Half-width q_t used for window t of a cell (errors s_1 .. s_{t-1} of that cell are known):
  transferred : q0 for every window;
  own_history : conformal quantile of the last W own errors once at least N_MIN are available, q0 before;
  tracking    : quantile tracking (the P step of conformal PID control, Angelopoulos, Candes and
                Tibshirani 2023): q_{t+1} = q_t + eta_t (1{s_t > q_t} - alpha), q_1 = q0, with
                eta_t = 0.1 * max of the last W errors, floored at 0. Its long-run coverage does not
                need exchangeable errors;
  wide_start  : tracking, but started from the largest own quantile among the source datasets
                (unseen settings only) instead of the pooled one;
  aci         : adaptive conformal inference (Gibbs and Candes 2021), alpha_{t+1} = alpha_t +
                gamma (alpha - 1{s_t > q_t}) with gamma = 0.005, applied to the last W own errors
                (q0 until N_MIN are available);
  own_cells   : the fixed quantile of the target's validation cells (groupwise), for reference.
W = 100 and N_MIN = 9 (the smallest n with a finite 90% conformal quantile) and the step sizes are the
defaults of the two papers or follow from the 90% target; nothing is tuned on these data.

Settings:
  unseen     : leave-one-dataset-out source models (lodo_transfer.py), q0 = source datasets' validation
               cells, on the main split's test cells;
  unseen_all : the same on EVERY cell of the left-out dataset (none was used for training or q0), with a
               cell-bootstrap interval of the coverage; own_cells is then leave-one-cell-out: the
               quantile of all other cells of the dataset;
  unseen_all_persistence : unseen_all with the persistence forecast (last SOH value) instead of the network:
               nothing is trained, so only the calibration is transferred;
  field      : laboratory model on the field vehicles, q0 = laboratory pooled quantile;
  own        : the main model on all five splits, q0 = the dataset's own validation quantile (does online
               calibration also remove the shortfall of XJTU and CALCE on some splits?);
  shift      : condition shift within BIT (fixed -> arbitrary) and within a manufacturer (warm -> cold),
               main / field model, q0 = validation cells of the other condition.
Reported per setting: coverage over windows and averaged over cells, mean width, interval score (SOH
points), coverage in the first 20 windows of a cell and after, coverage against the number of own
measurements already seen (recovery curve), median number of windows per cell.

Output: outputs/online_calibration.json
Run:    python online_calibration.py     (CPU)
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd

import charging_sensitivity as CS
import config
from interval_metrics import ALPHA, DATASETS, FIELD, SPLITS, files, fsq, load, residuals

W, N_MIN, GAMMA, ETA, FIRST, B = 100, 9, 0.005, 0.1, 20, config.N_BOOT
METHODS = ("transferred", "own_history", "tracking", "aci")
BINS = [0, 5, 10, 20, 30, 50, 75, 100, 150, 200, 10 ** 9]
O, C = config.OUTPUT_DIR, config.CACHE_DIR


def conformal(h, level=1 - ALPHA):
    """Split-conformal quantile (k-th order statistic) of the errors h; None when it is infinite."""
    n = len(h)
    k = int(np.ceil((n + 1) * level - 1e-12))
    return float(np.sort(h)[k - 1]) if 1 <= k <= n else None


def run_cell(s, q0):
    """Half-widths of every online method for one cell's error sequence s."""
    n = len(s)
    q = {m: np.empty(n) for m in METHODS}
    qt, at = q0, ALPHA
    for t in range(n):
        h = s[max(0, t - W):t]
        q["transferred"][t] = q0
        own = conformal(h) if len(h) >= N_MIN else None
        q["own_history"][t] = q0 if own is None else own
        q["tracking"][t] = qt
        if len(h) < N_MIN:
            qa = q0
        elif at <= 0:
            qa = float(h.max())          # the widest half-width the own errors support
        elif at >= 1:
            qa = 0.0
        else:
            v = conformal(h, 1 - at)
            qa = float(h.max()) if v is None else v
        q["aci"][t] = qa
        eta = ETA * s[max(0, t - W + 1):t + 1].max()
        qt = max(0.0, qt + eta * ((s[t] > qt) - ALPHA))
        at = at + GAMMA * (ALPHA - float(s[t] > qa))
    return q


def evaluate(s_by_cell, q_by_cell):
    """coverage, cell-averaged coverage, width, interval score (points), first-20 / later coverage, recovery
    curve (coverage of the windows whose number of earlier own errors falls into each bin)."""
    cov, cell_cov, width, score, first, later, step = [], [], [], [], [], [], []
    for c, s in s_by_cell.items():
        q = np.broadcast_to(q_by_cell[c], s.shape)
        ok = s <= q
        cov.append(ok)
        cell_cov.append(ok.mean())
        width.append(2 * q)
        score.append(2 * q + (2 / ALPHA) * np.maximum(s - q, 0))
        first.append(ok[:FIRST])
        later.append(ok[FIRST:])
        step.append(np.arange(len(s)))
    j = np.concatenate
    later, step, ok = j(later), j(step), j(cov)
    rec = [100 * float(ok[(step >= a) & (step < b)].mean()) if ((step >= a) & (step < b)).any() else None
           for a, b in zip(BINS[:-1], BINS[1:])]
    return {"coverage": 100 * float(ok.mean()), "cell_coverage": 100 * float(np.mean(cell_cov)),
            "cell_coverage_min": 100 * float(np.min(cell_cov)),
            "cell_share_below_80": 100 * float(np.mean(np.array(cell_cov) < 0.8)),
            "width": 100 * float(j(width).mean()), "interval_score": 100 * float(j(score).mean()),
            "first": 100 * float(j(first).mean()), "later": 100 * float(later.mean()) if len(later) else None,
            "recovery": rec}


def cell_ci(s_by_cell, q_by_cell, rng):
    """95% cell-bootstrap interval of the coverage over windows."""
    cells = list(s_by_cell)
    k = np.array([np.sum(s_by_cell[c] <= q_by_cell[c]) for c in cells], float)
    n = np.array([len(s_by_cell[c]) for c in cells], float)
    i = rng.integers(0, len(cells), (B, len(cells)))
    return [float(x) for x in np.percentile(100 * k[i].sum(1) / n[i].sum(1), [2.5, 97.5])]


def setting(err, cell, q0, q_own, q_wide=None, ci=False):
    """err, cell: test errors in time order within each cell; q_own a number or {cell: number}.
    Returns {method: metrics}."""
    cells = list(dict.fromkeys(cell))
    s = {c: err[cell == c] for c in cells}
    runs = {c: run_cell(s[c], q0) for c in cells}
    q = {m: {c: runs[c][m] for c in cells} for m in METHODS}
    if q_wide is not None:
        q["wide_start"] = {c: run_cell(s[c], q_wide)["tracking"] for c in cells}
    if q_own is not None:
        q["own_cells"] = {c: np.full(len(s[c]), q_own[c] if isinstance(q_own, dict) else q_own) for c in cells}
    out = {m: evaluate(s, v) for m, v in q.items()}
    if ci:
        rng = np.random.default_rng(0)
        for m in q:
            out[m]["ci"] = cell_ci(s, q[m], rng)
    out["n_cells"], out["median_windows"] = len(cells), float(np.median([len(x) for x in s.values()]))
    return out


def average(runs):
    """Mean over splits / seeds of every metric."""
    out = {"n_runs": len(runs), "n_cells": float(np.mean([r["n_cells"] for r in runs])),
           "median_windows": float(np.mean([r["median_windows"] for r in runs]))}
    for m in runs[0]:
        if not isinstance(runs[0][m], dict):
            continue
        out[m] = {}
        for k in runs[0][m]:
            if k in ("recovery", "ci"):
                cols = [[x for x in col if x is not None] for col in zip(*[r[m][k] for r in runs])]
                out[m][k] = [float(np.mean(x)) if x else None for x in cols]
            else:
                v = [r[m][k] for r in runs if r[m][k] is not None]
                out[m][k] = float(np.mean(v)) if v else None
        out[m]["coverage_range"] = [min(r[m]["coverage"] for r in runs), max(r[m]["coverage"] for r in runs)]
    return out


def unseen():
    main = load(files(42)[0])
    acc, every, ratio = {}, {}, {}
    for f in sorted(glob.glob(f"{O}/transfer_*_seed*.npz")):
        m = re.search(r"transfer_([A-Za-z]+)_seed(\d+)", os.path.basename(f))
        if m is None or os.path.basename(f).startswith("transfer_da_"):
            continue
        z, d = load(f), m[1]
        part = {p: np.unique(main[f"cell_{p}"][main[f"lab_{p}"] == d]) for p in ("val", "test")}
        r, t, v = np.abs(z["y"] - z["source"]), np.isin(z["cell"], part["test"]), np.isin(z["cell"], part["val"])
        rs = np.abs(z["y_v"] - z["source_v"])
        q0, qw = fsq(rs), max(fsq(rs[z["lab_v"] == g]) for g in np.unique(z["lab_v"]))
        acc.setdefault(d, []).append(setting(r[t], z["cell"][t], q0, fsq(r[v]), qw))
        u = np.unique(z["cell"])
        loco = {c: fsq(r[z["cell"] != c]) for c in u} if len(u) > 1 else None
        every.setdefault(d, []).append(setting(r, z["cell"], q0, loco, qw, ci=True))
        ratio.setdefault(d, []).append(q0 / fsq(r))
    res = {d: average(v) for d, v in every.items()}
    for d in res:
        res[d]["q0_over_own"] = float(np.mean(ratio[d]))
    return {d: average(v) for d, v in acc.items()}, res


def unseen_persistence():
    """unseen_all for the persistence forecast: q0 from the source datasets' validation cells of lodo_transfer.py."""
    df = pd.read_pickle(os.path.join(C, "soh_table.pkl"))
    w = config.INPUT_WINDOW
    err = {}
    for (d, c), g in df.groupby(["dataset", "cell_id"]):
        x = g.sort_values("cycle")["soh"].to_numpy()
        err[(d, c)] = np.abs(x[w:] - x[w - 1:-1])
    out = {}
    for d in DATASETS:
        f = f"{O}/transfer_{d}_seed42.npz"
        if not os.path.exists(f):
            continue
        z = load(f)
        val = sorted(set(zip(z["lab_v"], z["cell_v"])))
        by = {}
        for k in val:
            by.setdefault(k[0], []).append(err[k])
        by = {k: np.concatenate(v) for k, v in by.items()}
        q0, qw = fsq(np.concatenate(list(by.values()))), max(fsq(v) for v in by.values())
        tgt = {c: e for (g, c), e in err.items() if g == d and len(e)}
        r = np.concatenate(list(tgt.values()))
        cell = np.concatenate([[c] * len(e) for c, e in tgt.items()])
        loco = {c: fsq(r[cell != c]) for c in tgt}
        out[d] = average([setting(r, cell, q0, loco, qw, ci=True)])
        out[d]["q0_over_own"] = q0 / fsq(r)
    return out


def field():
    lab = load(f"{O}/conformal_groupwise_predictions_val.npz")
    q_lab = fsq(np.abs(lab["y_val"] - lab["mean_pred"]))
    std = load(f"{C}/field_processed.npz")["soh_std"].item()
    v, t = load(f"{O}/field_labmodel_val.npz"), load(f"{O}/field_labmodel_test.npz")
    out = {}
    for d in FIELD:
        a, b = v["lab_val"] == d, t["lab_test"] == d
        rv, rt = np.abs(v["y_val"] - v["mean_pred"])[a] * std[d], np.abs(t["y_test"] - t["mean_pred"])[b] * std[d]
        out[d] = average([setting(rt, t["cell_test"][b], q_lab * std[d], fsq(rv), ci=True)])
    return out


def own():
    acc = {}
    for s in SPLITS:
        R = residuals(s)
        for d in DATASETS:
            x = R[d]
            if len(x["rv"]) and len(x["rt"]):
                q = fsq(x["rv"])
                acc.setdefault(d, []).append(setting(x["rt"], x["ct"], q, q))
    return {d: average(v) for d, v in acc.items()}


def shift():
    acc = {}
    cond, _ = CS.conditions()
    f, names = cond["BIT"]
    for s in SPLITS:
        x = residuals(s)["BIT"]
        gv, gt = (np.array([f(str(u)) for u in x[c]], dtype=object) for c in ("cv", "ct"))
        for a, b in (("fixed", "arbitrary"), ("arbitrary", "fixed")):
            if (gv == a).any() and (gv == b).any() and (gt == b).any():
                m = gt == b
                acc.setdefault(f"BIT:{a}->{b}", []).append(
                    setting(x["rt"][m], x["ct"][m], fsq(x["rv"][gv == a]), fsq(x["rv"][gv == b])))
    # field: every test vehicle keeps all its events in order; q0 comes from the warm (cold) validation events
    for d, k, s, v, (err, cell, cls) in field_sequences():
        for a, b in (("high", "low"), ("low", "high")):
            acc.setdefault(f"{d}:{k}:{a}->{b}", []).append(run_masked(err, cell, cls == b, fsq(v[a]), fsq(v[b])))
    return {k: average(v) for k, v in acc.items()}


def run_masked(err, cell, mask, q0, q_own):
    """Online methods see every event of a vehicle in order; the metrics use the events of the new condition."""
    cells = [c for c in dict.fromkeys(cell) if mask[cell == c].any()]
    s, q = {}, {m: {} for m in METHODS}
    for c in cells:
        i = cell == c
        r = run_cell(err[i], q0)
        s[c] = err[i][mask[i]]
        for m in METHODS:
            q[m][c] = r[m][mask[i]]
    out = {m: evaluate(s, q[m]) for m in METHODS}
    out["own_cells"] = evaluate(s, {c: np.full(len(s[c]), q_own) for c in cells})
    out["n_cells"], out["median_windows"] = len(cells), float(np.median([len(x) for x in s.values()]))
    return out


def field_sequences():
    """(manufacturer, variable, split, {class: validation errors}, (test errors, vehicles, classes)) with every
    test vehicle's events in order; the class is the event's cell temperature above / below the median."""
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
    key = key.merge(cond[["vehicle", "charge_segment", "temp_c"]], on=["vehicle", "charge_segment"], how="left")
    assert len(key) == len(ev)
    df = preprocessing.add_soh(ev).merge(key[["vehicle", "cycle", "temp_c"]], left_on=["cell_id", "cycle"],
                                         right_on=["vehicle", "cycle"], how="left")
    w, k = config.INPUT_WINDOW, "temp_c"
    med = {d: float(df.loc[df.dataset == d, k].median()) for d in FIELD}
    cur = {c: g.sort_values("cycle")[k].to_numpy()[w:] for c, g in df.groupby("cell_id")}
    for s in SPLITS:
        sfx = "" if s == 42 else f"_split{s}"
        std = load(f"{C}/field_processed{sfx}.npz")["soh_std"].item()
        arr = {}
        for p in ("val", "test"):
            z = load(f"{O}/field{sfx}_{p}.npz")
            cell, r = z[f"cell_{p}"], np.abs(z[f"y_{p}"] - z["mean_pred"])
            x = np.concatenate([cur[c] for c in dict.fromkeys(cell)])
            assert len(x) == len(r)
            arr[p] = (r, z[f"lab_{p}"], x, cell)
        for d in FIELD:
            cls = {p: np.where(arr[p][2] > med[d], "high", "low") for p in arr}
            v = {h: arr["val"][0][(arr["val"][1] == d) & (cls["val"] == h)] * std[d] for h in ("low", "high")}
            m = arr["test"][1] == d
            yield d, k, s, v, (arr["test"][0][m] * std[d], arr["test"][3][m], cls["test"][m])


def main():
    un, un_all = unseen()
    out = {"settings": {"W": W, "N_MIN": N_MIN, "gamma": GAMMA, "eta": ETA, "first": FIRST, "bins": BINS},
           "unseen": un, "unseen_all": un_all, "unseen_all_persistence": unseen_persistence(), "field": field(), "own": own(), "shift": shift()}
    with open(os.path.join(O, "online_calibration.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    for sec in ("unseen", "unseen_all", "unseen_all_persistence", "field", "own", "shift"):
        for d, v in out[sec].items():
            print(f"\n{sec} {d}  runs {v['n_runs']} cells {v['n_cells']:.0f} windows/cell {v['median_windows']:.0f}")
            for m in METHODS + ("wide_start", "own_cells"):
                if m not in v:
                    continue
                x = v[m]
                print(f"   {m:12s} cov {x['coverage']:5.1f} {[round(a, 1) for a in x['coverage_range']]} cell {x['cell_coverage']:5.1f} "
                      f"(min {x['cell_coverage_min']:5.1f}) width {x['width']:6.2f} IS {x['interval_score']:6.2f} "
                      f"first {x['first']:5.1f} later {x['later'] if x['later'] is None else round(x['later'], 1)} "
                      f"{[round(a, 1) for a in x['ci']] if 'ci' in x else ''}")


if __name__ == "__main__":
    main()
