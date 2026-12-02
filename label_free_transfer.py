"""
Can the calibration quantile of a new population be set before any of its future SOH values are known?

transfer_law.py shows that the coverage of a transferred quantile is set by the error-scale ratio, and
that a group's own 90% error quantile q_B follows the cycle-to-cycle noise of its SOH history
(log q = a + b log mean_step). The history is the model's input, so it is available at deployment
without any label of the quantity being predicted. This script turns that observation into a
calibration rule and tests it with every group held out in turn.

For each split and each target group B (seven laboratory datasets, two vehicle manufacturers):
  noise_B   : mean absolute cycle-to-cycle SOH change inside B's validation input windows (no targets);
  law       : log q = a + b log noise, fitted on the OTHER eight groups of the same split;
  label-free: q_hat_B = exp(a + b log noise_B);
  guarded   : q_hat_B times the largest leave-one-out factor seen among the other eight groups
              (a margin chosen without B);
compared with
  pooled    : the 90% quantile of the pooled validation errors of the other eight groups (no B labels);
  transfer  : the quantile of each other group used as is (median coverage over sources);
  own       : B's own validation quantile (needs labelled B cells; the reference).
Coverage is measured on B's TEST cells, so nothing is fixed by construction. Widths are reported
relative to the own quantile (1 = the width B would get with its own labelled cells).

Output: outputs/label_free_transfer.json
Run:    python label_free_transfer.py      (CPU; after transfer_law.py)
"""
import json
import os

import numpy as np

import config
from interval_metrics import DATASETS, FIELD, SPLITS, files, fsq, load, residuals
from transfer_law import field_arrays

O, C = config.OUTPUT_DIR, config.CACHE_DIR
GROUPS = DATASETS + FIELD


def cover(r, q):
    return 100 * float(np.mean(r <= q))


def first_window_noise(z, part, d, std):
    """Mean over the cells of `part` of the noise in each cell's FIRST input window: what is known
    when the cell's first forecast is made."""
    m = z[f"lab_{part}"] == d
    X, cell, cyc = z[f"X_{part}"][m][:, :, 0] * std, z[f"cell_{part}"][m], z[f"window_cycle_indices_{part}"][m][:, 0]
    v = []
    for c in np.unique(cell):
        k = np.flatnonzero(cell == c)
        v.append(np.mean(np.abs(np.diff(X[k[np.argmin(cyc[k])]]))))
    return float(np.mean(v))


def split_groups(s):
    """{group: (noise of all validation windows, val errors, test errors, first-window noise of the
    validation cells, first-window noise of the test cells)} for one split, SOH units (fractions)."""
    out = {}
    z = load(files(s)[0])
    std, R = z["soh_std"].item(), residuals(s)
    for d in DATASETS:
        m = z["lab_val"] == d
        if m.any() and len(R[d]["rv"]) and len(R[d]["rt"]):
            st = np.abs(np.diff(z["X_val"][m][:, :, 0] * std[d], axis=1))
            out[d] = (float(np.mean(st)), R[d]["rv"], R[d]["rt"], first_window_noise(z, "val", d, std[d]),
                      first_window_noise(z, "test", d, std[d]))
    sfx = "" if s == 42 else f"_split{s}"
    z = load(f"{C}/field_processed{sfx}.npz")
    std, F = z["soh_std"].item(), field_arrays(s, "field")
    for d in FIELD:
        m = z["lab_val"] == d
        st = np.abs(np.diff(z["X_val"][m][:, :, 0] * std[d], axis=1))
        out[d] = (float(np.mean(st)), F["val"][d], F["test"][d], first_window_noise(z, "val", d, std[d]),
                  first_window_noise(z, "test", d, std[d]))
    return out


def fit(noise, q):
    x, y = np.log(noise), np.log(q)
    b = np.polyfit(x, y, 1)
    loo = []
    for i in range(len(x)):
        j = np.arange(len(x)) != i
        loo.append(abs(np.polyval(np.polyfit(x[j], y[j], 1), x[i]) - y[i]))
    return b, float(np.exp(max(loo)))


def evaluate():
    rows = []
    for s in SPLITS:
        G = split_groups(s)
        names = list(G)
        q = {g: fsq(G[g][1]) for g in names}
        for b in names:
            rest = [g for g in names if g != b]
            coef, margin = fit(np.array([G[g][0] for g in rest]), np.array([q[g] for g in rest]))
            qh = float(np.exp(np.polyval(coef, np.log(G[b][0]))))
            rt = G[b][2]
            c1, m1 = fit(np.array([G[g][3] for g in rest]), np.array([q[g] for g in rest]))
            q1 = float(np.exp(np.polyval(c1, np.log(G[b][4]))))
            pooled = fsq(np.concatenate([G[g][1] for g in rest]))
            tr = [cover(rt, q[g]) for g in rest]
            rows.append({"split": s, "target": b, "noise": G[b][0], "q_own": q[b], "q_label_free": qh,
                         "margin": margin, "q_pooled": pooled,
                         "cov_own": cover(rt, q[b]), "cov_label_free": cover(rt, qh),
                         "cov_guarded": cover(rt, qh * margin), "cov_pooled": cover(rt, pooled),
                         "q_first": q1, "margin_first": m1, "cov_first": cover(rt, q1),
                         "cov_first_guarded": cover(rt, q1 * m1), "w_first": q1 / q[b], "w_first_guarded": q1 * m1 / q[b],
                         "cov_transfer_median": float(np.median(tr)), "cov_transfer_min": float(min(tr)),
                         "w_label_free": qh / q[b], "w_guarded": qh * margin / q[b], "w_pooled": pooled / q[b]})
    return rows


def summarise(rows):
    methods = ("own", "label_free", "guarded", "first", "first_guarded", "pooled", "transfer_median")
    per = {}
    for g in GROUPS:
        r = [x for x in rows if x["target"] == g]
        if r:
            per[g] = {m: float(np.mean([x[f"cov_{m}"] for x in r])) for m in methods}
            per[g].update({f"w_{m}": float(np.median([x[f"w_{m}"] for x in r])) for m in ("label_free", "guarded", "first", "first_guarded", "pooled")})
            per[g]["n_splits"] = len(r)
    allr = {}
    for m in methods:
        c = np.array([x[f"cov_{m}"] for x in rows])
        allr[m] = {"mean_abs_dev": float(np.mean(np.abs(c - 90))), "worst": float(c.min()),
                   "share_80_plus": 100 * float(np.mean(c >= 80)), "median": float(np.median(c))}
    for m in ("label_free", "guarded", "first", "first_guarded", "pooled"):
        w = np.array([x[f"w_{m}"] for x in rows])
        allr[m]["width_median"] = float(np.median(w))
        allr[m]["width_p90"] = float(np.percentile(w, 90))
    return per, allr


def main():
    rows = evaluate()
    per, allr = summarise(rows)
    with open(os.path.join(O, "label_free_transfer.json"), "w") as fh:
        json.dump({"per_group": per, "overall": allr, "rows": rows}, fh, indent=1)
    print(f"{'group':7s} {'own':>6s} {'free':>6s} {'guard':>6s} {'pool':>6s} {'xfer':>6s}  w_free w_guard w_pool")
    for g, v in per.items():
        print(f"{g:7s} {v['own']:6.1f} {v['label_free']:6.1f} {v['guarded']:6.1f} {v['pooled']:6.1f} "
              f"{v['transfer_median']:6.1f}  {v['w_label_free']:6.2f} {v['w_guarded']:6.2f} {v['w_pooled']:6.2f}")
    for m, v in allr.items():
        print(m, {k: round(x, 2) for k, x in v.items()})


if __name__ == "__main__":
    main()
