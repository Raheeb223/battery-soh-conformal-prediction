"""
A start for the online update that needs nothing from the target but each cell's first input window.

online_calibration.py starts quantile tracking from the source datasets' pooled quantile q0, so the
first forecasts of a cell from another population are mis-calibrated until its own errors arrive. Here
each cell of a left-out dataset starts instead from its own label-free half-width:
    q_start(cell) = margin * exp(a + b log noise(cell)),
where noise(cell) is the mean absolute cycle-to-cycle SOH change in the cell's FIRST input window (known
when its first forecast is made), and (a, b, margin) are fitted on the SOURCE datasets only: their
validation errors under the same leave-one-dataset-out model and their validation cells' first-window
noise; margin is the largest leave-one-source-out factor. Nothing of the target is used.

For every cell of each left-out dataset (lodo_transfer.py models, all seeds):
  pooled_fixed   : q0 for every window (as in online_calibration.py, "transferred");
  pooled_track   : tracking from q0 (online_calibration.py, "tracking");
  noise_fixed    : q_start for every window;
  noise_track    : tracking from q_start;
  own_cells      : leave-one-cell-out quantile of the other cells of the dataset (needs labels).
Metrics as in online_calibration.py: coverage, coverage in the first 20 windows of a cell and after,
cell-averaged coverage, share of cells below 80%, width and interval score (SOH points).

Output: outputs/noise_start_online.json
Run:    python noise_start_online.py      (CPU; after lodo_transfer.py)
"""
import glob
import json
import os
import re

import numpy as np

import config
from interval_metrics import files, fsq, load
from label_free_transfer import fit
from online_calibration import average, evaluate, run_cell

O = config.OUTPUT_DIR


def first_noise_by_cell():
    """{cell: noise of its first input window} for every cell of the main-split cache (SOH units)."""
    z = load(files(42)[0])
    std = z["soh_std"].item()
    out = {}
    for p in ("train", "val", "test"):
        X, cell, lab, cyc = z[f"X_{p}"][:, :, 0], z[f"cell_{p}"], z[f"lab_{p}"], z[f"window_cycle_indices_{p}"][:, 0]
        for c in np.unique(cell):
            k = np.flatnonzero(cell == c)
            i = k[np.argmin(cyc[k])]
            out[c] = float(np.mean(np.abs(np.diff(X[i] * std[lab[i]]))))
    return out


def one(z, noise):
    r, cell = np.abs(z["y"] - z["source"]), z["cell"]
    rs, lab_v, cell_v = np.abs(z["y_v"] - z["source_v"]), z["lab_v"], z["cell_v"]
    groups = list(np.unique(lab_v))
    nz = np.array([np.mean([noise[c] for c in np.unique(cell_v[lab_v == g])]) for g in groups])
    qg = np.array([fsq(rs[lab_v == g]) for g in groups])
    coef, margin = fit(nz, qg)
    q0 = fsq(rs)
    cells = list(dict.fromkeys(cell))
    s = {c: r[cell == c] for c in cells}
    qs = {c: margin * float(np.exp(np.polyval(coef, np.log(noise[c])))) for c in cells}
    q = {"pooled_fixed": {c: np.full(len(s[c]), q0) for c in cells},
         "pooled_track": {c: run_cell(s[c], q0)["tracking"] for c in cells},
         "noise_fixed": {c: np.full(len(s[c]), qs[c]) for c in cells},
         "noise_track": {c: run_cell(s[c], qs[c])["tracking"] for c in cells}}
    if len(cells) > 1:
        q["own_cells"] = {c: np.full(len(s[c]), fsq(r[cell != c])) for c in cells}
    out = {m: evaluate(s, v) for m, v in q.items()}
    out["n_cells"], out["median_windows"] = len(cells), float(np.median([len(x) for x in s.values()]))
    out["margin"], out["slope"] = margin, float(coef[0])
    out["start_over_own"] = float(np.median([qs[c] for c in cells]) / fsq(r))
    return out


def main():
    noise = first_noise_by_cell()
    runs = {}
    for f in sorted(glob.glob(f"{O}/transfer_*_seed*.npz")):
        m = re.search(r"transfer_([A-Za-z]+)_seed(\d+)", os.path.basename(f))
        if m is None or os.path.basename(f).startswith("transfer_da_"):
            continue
        runs.setdefault(m[1], []).append(one(load(f), noise))
    res = {}
    for d, v in runs.items():
        res[d] = average(v)
        for k in ("margin", "slope", "start_over_own"):
            res[d][k] = float(np.mean([x[k] for x in v]))
    keys = ("pooled_fixed", "pooled_track", "noise_fixed", "noise_track", "own_cells")
    dev = {k: float(np.mean([abs(res[d][k]["coverage"] - 90) for d in res if k in res[d]])) for k in keys}
    first = {k: float(np.mean([res[d][k]["first"] for d in res if k in res[d]])) for k in keys}
    with open(os.path.join(O, "noise_start_online.json"), "w") as fh:
        json.dump({"per_dataset": res, "mean_abs_dev": dev, "mean_first": first}, fh, indent=1)
    print(f"{'dataset':7s} " + " ".join(f"{k:>22s}" for k in keys))
    for d, v in res.items():
        print(f"{d:7s} " + " ".join(f"{v[k]['coverage']:6.1f} f{v[k]['first']:5.1f} IS{v[k]['interval_score']:6.2f}"
                                    if k in v else f"{'-':>22s}" for k in keys), f"start/own {v['start_over_own']:.2f}")
    print("mean |cov-90|", {k: round(x, 1) for k, x in dev.items()})
    print("mean first-20 coverage", {k: round(x, 1) for k, x in first.items()})


if __name__ == "__main__":
    main()
