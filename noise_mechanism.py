"""
When is the history noise a good proxy for the forecast error, and when is it not?

The frozen rule (outputs/label_free_law_frozen.json) predicts the 90% error quantile of a population from
its history noise nu (mean |SOH(k+1) - SOH(k)| over the input windows): q_law = exp(a) * nu^b. A one-step
forecast error has two parts: the cycle-to-cycle scatter of the next measurement, which the noise sees,
and an error in the forecast of the trend (a change of fade rate, a knee, a regime the network did not
learn), which it does not. The rule should therefore hold where the scatter dominates and under-predict
where the history is smooth relative to how the trend moves.

The ratio F = q_observed / q_law (1 = the rule is exact; above the guard margin, the guarded rule is too
narrow) is computed, with the main network's errors on validation and test cells of all five splits
pooled (a descriptive analysis; nothing is calibrated here), for groups defined by:

  ageing stage    : SOH at the end of the input window, in bands (>= 0.95, 0.90-0.95, 0.85-0.90, < 0.85);
  charging rate   : MIT slow / fast, XJTU 2C / 3C (charging_sensitivity.conditions);
  charge profile  : BIT fixed / arbitrary;
  temperature     : NASA cells at 4, 24, and 43 C ambient (from the raw files);
  chemistry       : LFP (MIT; and HUST, the external test), NMC/NCM (RWTH, XJTU), LCO (CALCE);
  per cell        : fade rate, history noise, and smoothness = fade per cycle / noise; Spearman correlation
                    of log F with each, over all cells with at least 40 windows and within each dataset.

Output: outputs/noise_mechanism.json
Run:    python noise_mechanism.py      (CPU; after the main model, extract_cycles.py, external_validation.py)
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import charging_sensitivity as CS
import config
from interval_metrics import DATASETS, SPLITS, files, fsq, load, residuals

O, C = config.OUTPUT_DIR, config.CACHE_DIR
BANDS = ((0.95, 9.0, ">=0.95"), (0.90, 0.95, "0.90-0.95"), (0.85, 0.90, "0.85-0.90"), (-9.0, 0.85, "<0.85"))
CHEM = {"LFP": ("MIT",), "NMC/NCM": ("RWTH", "XJTU"), "LCO": ("CALCE",)}
MIN_WINDOWS = 40


def windows():
    """One row per (split, part, window): dataset, cell, absolute error, window noise, end SOH, window slope."""
    rows = []
    for s in SPLITS:
        z = load(files(s)[0])
        std, mean, R = z["soh_std"].item(), z["soh_mean"].item(), residuals(s)
        for p, k in (("val", "rv"), ("test", "rt")):
            for d in DATASETS:
                m = z[f"lab_{p}"] == d
                if not m.any():
                    continue
                X = z[f"X_{p}"][m][:, :, 0] * std[d] + (mean[d] if isinstance(mean, dict) else mean)
                dx = np.diff(X, axis=1)
                rows.append(pd.DataFrame({"split": s, "dataset": d, "cell": z[f"cell_{p}"][m], "err": R[d][k],
                                          "noise": np.mean(np.abs(dx), 1), "soh": X[:, -1],
                                          "slope": (X[:, -1] - X[:, 0]) / (X.shape[1] - 1)}))
    return pd.concat(rows, ignore_index=True)


def nasa_ambient():
    raw = pd.read_pickle(os.path.join(C, "raw_cycles", "NASA.pkl"))
    return raw.groupby("cell_id")["ambient"].median().to_dict()


def factor(g, law):
    """q observed, q of the rule, F, for the windows g."""
    q, nu = fsq(g["err"].to_numpy()), float(g["noise"].mean())
    ql = float(np.exp(law["intercept"]) * nu ** law["slope"])
    return {"n_windows": int(len(g)), "n_cells": int(g["cell"].nunique()), "noise": 100 * nu, "q": 100 * q,
            "q_law": 100 * ql, "F": q / ql, "within_margin": bool(q / ql <= law["guard_margin"])}


def main():
    law = json.load(open(os.path.join(O, "label_free_law_frozen.json")))
    w = windows()
    out = {"law": {k: law[k] for k in ("intercept", "slope", "guard_margin")}, "dataset": {}, "stage": {},
           "condition": {}, "chemistry": {}}
    for d, g in w.groupby("dataset"):
        out["dataset"][d] = factor(g, law)
        out["stage"][d] = {lab: factor(g[(g.soh >= lo) & (g.soh < hi)], law)
                           for lo, hi, lab in BANDS if ((g.soh >= lo) & (g.soh < hi)).sum() >= MIN_WINDOWS}
    cond, _ = CS.conditions()
    for d, (f, names) in cond.items():
        g = w[w.dataset == d]
        lab = np.array([f(str(c)) for c in g["cell"]], dtype=object)
        out["condition"][d] = {n: factor(g[lab == n], law) for n in names if (lab == n).sum() >= MIN_WINDOWS}
    amb = nasa_ambient()
    g = w[w.dataset == "NASA"]
    t = g["cell"].map(lambda c: amb.get(str(c)))
    out["condition"]["NASA"] = {f"{int(x)}C": factor(g[t == x], law) for x in sorted(t.dropna().unique())
                                if (t == x).sum() >= MIN_WINDOWS}
    for chem, ds in CHEM.items():
        out["chemistry"][chem] = factor(w[w.dataset.isin(ds)], law)
    xv = json.load(open(os.path.join(O, "external_validation.json")))
    r0 = xv["runs"]
    nu, q = float(np.mean([r["noise"] for r in r0])), float(np.mean([r["q_own"] for r in r0]))
    ql = float(np.exp(law["intercept"]) * nu ** law["slope"])
    out["chemistry"]["LFP (HUST, external)"] = {"noise": 100 * nu, "q": 100 * q, "q_law": 100 * ql, "F": q / ql,
                                                "within_margin": bool(q / ql <= law["guard_margin"])}
    tj = os.path.join(O, "external_validation_tongji.json")
    if os.path.exists(tj):
        r0 = json.load(open(tj))["runs"]
        nu, q = float(np.mean([r["noise"] for r in r0])), float(np.mean([r["q_own"] for r in r0]))
        ql = float(np.exp(law["intercept"]) * nu ** law["slope"])
        out["chemistry"]["NCA/NCM (Tongji, external)"] = {"noise": 100 * nu, "q": 100 * q, "q_law": 100 * ql,
                                                          "F": q / ql, "within_margin": bool(q / ql <= law["guard_margin"])}
    # per cell: is the rule's error explained by how smooth the history is relative to its trend?
    cells = []
    for (d, c), g in w.groupby(["dataset", "cell"]):
        if len(g) < MIN_WINDOWS:
            continue
        f = factor(g, law)
        fade = float(-g["slope"].mean())
        cells.append({"dataset": d, "cell": str(c), "F": f["F"], "noise": f["noise"] / 100, "fade": fade,
                      "smooth": max(fade, 1e-9) / (f["noise"] / 100)})
    cd = pd.DataFrame(cells)

    def sp(a, b):
        return float(spearmanr(a, b)[0])
    per_cell = {"n_cells": int(len(cd)), "share_within_margin": 100 * float(np.mean(cd.F <= law["guard_margin"])),
                "F_median": float(cd.F.median()), "F_p10": float(cd.F.quantile(0.1)), "F_p90": float(cd.F.quantile(0.9))}
    for k in ("noise", "fade", "smooth"):
        per_cell[f"spearman_{k}"] = sp(np.log(cd.F), np.log(cd[k].clip(lower=1e-9)))
        within = [sp(np.log(g.F), np.log(g[k].clip(lower=1e-9))) for _, g in cd.groupby("dataset") if len(g) >= 8]
        per_cell[f"spearman_{k}_within_median"] = float(np.median(within))
        per_cell[f"spearman_{k}_within_n"] = len(within)
    # smoothness tertiles over all cells
    edges = cd.smooth.quantile([1 / 3, 2 / 3]).to_numpy()
    tert = np.digitize(cd.smooth, edges)
    per_cell["smooth_tertiles"] = {name: {"F_median": float(cd.F[tert == i].median()),
                                          "share_within_margin": 100 * float(np.mean(cd.F[tert == i] <= law["guard_margin"])),
                                          "n": int((tert == i).sum())}
                                   for i, name in enumerate(("rough", "middle", "smooth"))}
    out["per_cell"] = per_cell
    with open(os.path.join(O, "noise_mechanism.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    for k in ("dataset", "condition", "chemistry"):
        print(k)
        for a, v in out[k].items():
            if "F" in v:
                print(f"  {a:22s} F {v['F']:.2f} noise {v['noise']:.3f} q {v['q']:.3f}")
            else:
                print(" ", a, {b: round(x["F"], 2) for b, x in v.items()})
    print("stage")
    for a, v in out["stage"].items():
        print(" ", a, {b: round(x["F"], 2) for b, x in v.items()})
    print(json.dumps(per_cell, indent=1))


if __name__ == "__main__":
    main()
