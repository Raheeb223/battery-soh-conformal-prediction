"""
How much width does the safety margin cost, and how fast does the online update remove it?

noise_start_online.py starts every cell of a left-out dataset from q_start = margin * exp(a + b log noise),
with the margin set to the largest leave-one-source-out factor, and then tracks the cell's own errors with
step size ETA (online_calibration.py). This script varies the two choices that set the trade-off between
coverage and width, everything else unchanged:

  k   : the start is k times the margin-free half-width, k in {1, 1.5, 2, 3} and k = margin (the protocol);
  eta : the tracking step, as a multiple of the largest recent error, in {0.05, 0.1 (protocol), 0.2, 0.4}.

For each pair the coverage, the coverage in a cell's first 20 windows, the interval score relative to the
protocol's (geometric mean over datasets), and the mean width relative to the target's own leave-one-cell-out quantile are averaged over the seven
left-out datasets (each dataset the mean over its seeds). The protocol is not re-chosen from this table:
it was fixed before (freeze_label_free_law.py); the table shows what other choices would have cost.

Output: outputs/efficiency_tradeoff.json
Run:    python efficiency_tradeoff.py      (CPU; after lodo_transfer.py)
"""
import glob
import json
import os
import re

import numpy as np

import config
import online_calibration as OC
from interval_metrics import fsq, load
from label_free_transfer import fit
from noise_start_online import first_noise_by_cell

O = config.OUTPUT_DIR
KS = (1.0, 1.5, 2.0, 3.0, "margin")
ETAS = (0.05, 0.1, 0.2, 0.4)


def one(z, noise):
    r, cell = np.abs(z["y"] - z["source"]), z["cell"]
    rs, lab_v, cell_v = np.abs(z["y_v"] - z["source_v"]), z["lab_v"], z["cell_v"]
    groups = list(np.unique(lab_v))
    nz = np.array([np.mean([noise[c] for c in np.unique(cell_v[lab_v == g])]) for g in groups])
    coef, margin = fit(nz, np.array([fsq(rs[lab_v == g]) for g in groups]))
    cells = list(dict.fromkeys(cell))
    s = {c: r[cell == c] for c in cells}
    base = {c: float(np.exp(np.polyval(coef, np.log(noise[c])))) for c in cells}
    own = ({c: fsq(r[cell != c]) for c in cells} if len(cells) > 1 else {c: fsq(r) for c in cells})
    out = {}
    for k in KS:
        kk = margin if k == "margin" else k
        for eta in ETAS:
            OC.ETA = eta
            q = {c: OC.run_cell(s[c], kk * base[c])["tracking"] for c in cells}
            e = OC.evaluate(s, q)
            e["width_over_own"] = float(np.mean(np.concatenate([q[c] / own[c] for c in cells])))
            e["start_over_own"] = float(np.median([kk * base[c] / own[c] for c in cells]))
            out[f"{k}|{eta}"] = e
        q = {c: np.full(len(s[c]), kk * base[c]) for c in cells}
        e = OC.evaluate(s, q)
        e["width_over_own"] = float(np.mean([kk * base[c] / own[c] for c in cells]))
        out[f"{k}|fixed"] = e
    OC.ETA = 0.1
    out["margin"] = margin
    return out


def main():
    assert OC.ETA == 0.1
    noise = first_noise_by_cell()
    runs = {}
    for f in sorted(glob.glob(f"{O}/transfer_*_seed*.npz")):
        m = re.search(r"transfer_([A-Za-z]+)_seed(\d+)", os.path.basename(f))
        if m is None or os.path.basename(f).startswith("transfer_da_"):
            continue
        runs.setdefault(m[1], []).append(one(load(f), noise))
    keys = [k for k in runs[next(iter(runs))][0] if k != "margin"]
    metr = ("coverage", "first", "interval_score", "width_over_own", "cell_share_below_80")
    per = {d: {k: {x: float(np.mean([r[k][x] for r in v])) for x in metr} for k in keys} for d, v in runs.items()}
    for d, v in runs.items():
        per[d]["margin"] = float(np.mean([r["margin"] for r in v]))
        for k in keys:   # interval score relative to the protocol, so datasets of different scale weigh alike
            per[d][k]["is_over_protocol"] = per[d][k]["interval_score"] / per[d]["margin|0.1"]["interval_score"]
    metr = metr + ("is_over_protocol",)
    summary = {}
    for k in keys:
        summary[k] = {x: float(np.exp(np.mean([np.log(per[d][k][x]) for d in per]))) if x in ("is_over_protocol", "width_over_own")
                      else float(np.mean([per[d][k][x] for d in per])) for x in metr}
        summary[k]["min_coverage"] = float(min(per[d][k]["coverage"] for d in per))
        summary[k]["n_at_least_90"] = int(sum(per[d][k]["coverage"] >= 90 for d in per))
        summary[k]["n_at_least_85"] = int(sum(per[d][k]["coverage"] >= 85 for d in per))
    with open(os.path.join(O, "efficiency_tradeoff.json"), "w") as fh:
        json.dump({"ks": [str(k) for k in KS], "etas": list(ETAS), "summary": summary, "per_dataset": per}, fh, indent=1)
    print(f"{'k|eta':14s} cov   min  >=90 >=85 first IS/prot  w/own")
    for k, v in summary.items():
        print(f"{k:14s} {v['coverage']:5.1f} {v['min_coverage']:5.1f} {v['n_at_least_90']:3d} {v['n_at_least_85']:3d} "
              f"{v['first']:5.1f} {v['is_over_protocol']:7.2f} {v['width_over_own']:6.2f}")


if __name__ == "__main__":
    main()
