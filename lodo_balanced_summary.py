"""
Does the dataset balance of training change the transfer results? The standard source-only models of
lodo_transfer.py (seed 42) against the dataset-balanced ones of lodo_balanced.py (seed 42), on all cells of
each left-out dataset:
  Mae        : mean absolute error (SOH points);
  PoolCov    : coverage of the pooled source validation quantile;
  ProtCov    : coverage of the protocol (roughness start with margin, quantile tracking);
  OwnIS      : interval score with the leave-one-cell-out own quantile, i.e. the predictor's quality once
               calibration is right (SOH points);
  OwnISRel   : balanced over standard OwnIS (below 1: the balanced predictor is better).

Output: outputs/lodo_balanced_summary.json
Run:    python lodo_balanced_summary.py     (after lodo_balanced.py and lodo_transfer.py)
"""
import json
import os

import numpy as np

import config
from interval_metrics import ALPHA, fsq, load
from label_free_transfer import fit
from noise_start_online import first_noise_by_cell
from online_calibration import run_cell

O = config.OUTPUT_DIR
TARGETS = ("MIT", "RWTH", "XJTU", "BIT", "CALCE", "Oxford", "NASA")


def interval_score(e, q):
    return float(np.mean(2 * q + (2 / ALPHA) * np.maximum(e - q, 0)))


def scores(z, noise):
    y, pred, cell = z["y"].astype(float), z["source"].astype(float), z["cell"]
    r = np.abs(y - pred)
    rv = np.abs(z["y_v"] - z["source_v"]).astype(float)
    lab_v, cell_v = z["lab_v"], z["cell_v"]
    groups = list(np.unique(lab_v))
    nz = np.array([np.mean([noise[c] for c in np.unique(cell_v[lab_v == g])]) for g in groups])
    coef, margin = fit(nz, np.array([fsq(rv[lab_v == g]) for g in groups]))
    cells = list(dict.fromkeys(cell))
    hit, own_q = [], []
    for c in cells:
        s = r[cell == c]
        q = run_cell(s, margin * float(np.exp(np.polyval(coef, np.log(noise[c])))))["tracking"]
        hit.append(s <= q)
        own_q.append(np.full(len(s), fsq(r[cell != c]) if len(cells) > 1 else fsq(r)))
    e = np.concatenate([r[cell == c] for c in cells])
    return {"Mae": 100 * float(r.mean()), "PoolCov": 100 * float(np.mean(r <= fsq(rv))),
            "ProtCov": 100 * float(np.mean(np.concatenate(hit))), "OwnIS": 100 * interval_score(e, np.concatenate(own_q))}


def main():
    noise = first_noise_by_cell()
    per = {}
    for d in TARGETS:
        a = scores(load(os.path.join(O, f"transfer_{d}_seed42.npz")), noise)
        b = scores(load(os.path.join(O, f"transfer_balanced_{d}_seed42.npz")), noise)
        per[d] = {**{k + "Std": v for k, v in a.items()}, **{k + "Bal": v for k, v in b.items()},
                  "OwnISRel": b["OwnIS"] / a["OwnIS"]}
    summ = {k: float(np.mean([v[k] for v in per.values()])) for k in per[TARGETS[0]] if k not in ("OwnISRel",)}
    summ["OwnISRel"] = float(np.exp(np.mean(np.log([v["OwnISRel"] for v in per.values()]))))
    summ["BetterN"] = float(sum(v["OwnISRel"] < 1 for v in per.values()))
    summ["ProtMinBal"] = float(min(v["ProtCovBal"] for v in per.values()))
    summ["ProtMinStd"] = float(min(v["ProtCovStd"] for v in per.values()))
    out = {"per_dataset": per, "summary": summ}
    with open(os.path.join(O, "lodo_balanced_summary.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    for d, v in per.items():
        print(d, {k: round(x, 3) for k, x in v.items()})
    print({k: round(x, 3) for k, x in summ.items()})


if __name__ == "__main__":
    main()
