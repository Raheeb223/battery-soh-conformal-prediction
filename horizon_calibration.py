"""
The calibration protocol at forecast horizons of 10 and 50 cycles.

horizon_experiment.py trained the same model on the main split with the target moved h cycles ahead. Its
predictor has seen every laboratory dataset, so this tests the transfer of the CALIBRATION only, which
is the part the protocol replaces. For each horizon h and each dataset B in turn (the target):

  roughness rule : log q = a + b log nu fitted on the other datasets (validation windows: 90% quantile of
                   their errors against the mean history roughness nu of their validation cells' first
                   windows), with the margin of label_free_transfer.fit (largest leave-one-out factor
                   among those datasets); the target is in neither the fit nor the margin;
  start          : for each test cell of B, the rule at the roughness of its first input window, times
                   the margin;
  pooled         : the 90% quantile of the validation errors of all datasets except B;
  online update  : quantile tracking (Eq. track) with the outcome of a forecast known only h forecasts
                   later, so the update at forecast t uses the error of forecast t - h; "_online" with the
                   step eta of the one-step update, "_scaled" with the step eta / h (round 8);
  own            : the 90% quantile of B's own validation cells (needs B's labelled cells; reference).

Reported per horizon and dataset: coverage, interval score over the own-cell interval score, width over
the own width, and coverage of each cell's first 20 forecasts. Errors in SOH units of each dataset.

Output: outputs/horizon_calibration.json (and outputs/horizon<h>_mc_valtest.npz, the MC-Dropout means)
Run:    python horizon_calibration.py     (GPU for the predictions, once; after horizon_experiment.py)
"""
import json
import os

import numpy as np
import torch

import config
from interval_metrics import ALPHA, fsq
from label_free_transfer import fit
from model import build_model, mc_dropout_predict
from online_calibration import ETA, W

O, C = config.OUTPUT_DIR, config.CACHE_DIR
HORIZONS = (1, 5, 10, 25, 50)
DATASETS = ("MIT", "RWTH", "XJTU", "BIT", "CALCE", "Oxford", "NASA")
FIRST = 20
METHODS = ("pooled", "pooled_online", "pooled_scaled", "rough", "rough_online", "rough_scaled", "own")


def predictions(h):
    """MC-Dropout means of the horizon-h model on validation and test windows (z units of each dataset)."""
    if h == 1:
        v = np.load(f"{O}/conformal_groupwise_predictions_val.npz", allow_pickle=True)
        t = np.load(f"{O}/conformal_groupwise_predictions.npz", allow_pickle=True)
        return {"val": v["mean_pred"], "test": t["mean_pred"]}, np.load(f"{C}/processed.npz", allow_pickle=True)
    path = f"{O}/horizon{h}_mc_valtest.npz"
    cache = np.load(f"{C}/processed_h{h}.npz", allow_pickle=True)
    if not os.path.exists(path):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = build_model("full").to(dev)
        model.load_state_dict(torch.load(f"{O}/horizon{h}_groupwise_model.pt", map_location=dev, weights_only=True))
        torch.manual_seed(0)
        out = {p: mc_dropout_predict(model, torch.tensor(cache[f"X_{p}"]).to(dev))[0].cpu().numpy() for p in ("val", "test")}
        np.savez(path, **out)
    z = np.load(path)
    return {"val": z["val"], "test": z["test"]}, cache


def track(s, q0, delay, scaled=False):
    """Quantile tracking where the error of forecast t is known from forecast t + delay on.

    scaled: step eta / delay instead of eta. With a delay of d forecasts, d updates are made from misses
    that the current half-width has not yet answered, so a full step overshoots; eta / d keeps the total
    reaction to one run of misses the same as at a delay of one. At d = 1 both are the same update."""
    eta = ETA / max(delay, 1) if scaled else ETA
    q, qt = np.empty(len(s)), q0
    for t in range(len(s)):
        j = t - delay
        if j >= 0:
            qt = max(0.0, qt + eta * s[max(0, j - W + 1):j + 1].max() * ((s[j] > qt) - ALPHA))
        q[t] = qt
    return q


def interval_score(e, q):
    return float(np.mean(2 * q + (2 / ALPHA) * np.maximum(e - q, 0)))


def run(h):
    pred, c = predictions(h)
    std = c["soh_std"].item()
    groups = {}
    for p in ("val", "test"):
        X, y, lab, cell = c[f"X_{p}"][:, :, 0], c[f"y_{p}"], c[f"lab_{p}"], c[f"cell_{p}"]
        cyc = c[f"window_cycle_indices_{p}"][:, 0]
        sc = np.array([std[d] for d in lab])
        e = np.abs(y - pred[p]) * sc
        rough = np.mean(np.abs(np.diff(X, axis=1)), axis=1) * sc
        for d in DATASETS:
            m = lab == d
            if not m.any():
                continue
            cells = {}
            for k in np.flatnonzero(m)[np.lexsort((cyc[m], cell[m]))]:
                cells.setdefault(cell[k], []).append(k)
            groups.setdefault(d, {})[p] = {"e": e, "cells": cells, "rough": rough}
    out = {}
    for b in DATASETS:
        if "test" not in groups[b] or "val" not in groups[b]:
            continue
        rest = [d for d in DATASETS if d != b and "val" in groups[d]]
        def val_err(d):
            g = groups[d]["val"]
            return np.concatenate([g["e"][k] for k in g["cells"].values()])
        def val_rough(d):
            g = groups[d]["val"]
            return float(np.mean([g["rough"][k[0]] for k in g["cells"].values()]))
        coef, margin = fit(np.array([val_rough(d) for d in rest]), np.array([fsq(val_err(d)) for d in rest]))
        q_pool, q_own = fsq(np.concatenate([val_err(d) for d in rest])), fsq(val_err(b))
        g = groups[b]["test"]
        res = {m: {"hit": [], "q": [], "e": [], "first": []} for m in METHODS}
        for k in g["cells"].values():
            s = g["e"][k]
            start = margin * float(np.exp(np.polyval(coef, np.log(g["rough"][k[0]]))))
            qs = {"pooled": np.full(len(s), q_pool), "pooled_online": track(s, q_pool, h),
                  "pooled_scaled": track(s, q_pool, h, True), "rough": np.full(len(s), start),
                  "rough_online": track(s, start, h), "rough_scaled": track(s, start, h, True),
                  "own": np.full(len(s), q_own)}
            for m, q in qs.items():
                res[m]["hit"].append(s <= q)
                res[m]["first"].append((s <= q)[:FIRST])
                res[m]["q"].append(q)
                res[m]["e"].append(s)
        own_is = interval_score(np.concatenate(res["own"]["e"]), np.concatenate(res["own"]["q"]))
        own_w = float(np.mean(np.concatenate(res["own"]["q"])))
        out[b] = {"margin": margin, "cells": len(g["cells"])}
        for m, r in res.items():
            e, q = np.concatenate(r["e"]), np.concatenate(r["q"])
            out[b][m] = {"coverage": 100 * float(np.mean(np.concatenate(r["hit"]))),
                         "first": 100 * float(np.mean(np.concatenate(r["first"]))),
                         "is_over_own": interval_score(e, q) / own_is if own_is > 0 else None,
                         "width_over_own": float(np.mean(q)) / own_w if own_w > 0 else None}
    return out


def summary(per):
    out = {}
    for m in METHODS:
        cov = [v[m]["coverage"] for v in per.values()]
        isr = [v[m]["is_over_own"] for v in per.values() if v[m]["is_over_own"]]
        out[m] = {"coverage": float(np.mean(cov)), "min": float(np.min(cov)), "max": float(np.max(cov)),
                  "n_at_least_90": int(sum(c >= 89.95 for c in cov)),
                  "first": float(np.mean([v[m]["first"] for v in per.values()])),
                  "is_over_own": float(np.exp(np.mean(np.log(isr))))}
    return out


def main():
    res = {}
    for h in HORIZONS:
        per = run(h)
        res[str(h)] = {"per_dataset": per, "summary": summary(per)}
        print(f"h={h}")
        for m, v in res[str(h)]["summary"].items():
            print(f"  {m:14s}", {k: round(x, 2) for k, x in v.items()})
        print("  per dataset rough_online:", {d: round(v["rough_online"]["coverage"], 1) for d, v in per.items()})
    with open(os.path.join(O, "horizon_calibration.json"), "w") as fh:
        json.dump({"horizons": list(HORIZONS), "first": FIRST, "results": res}, fh, indent=1)


if __name__ == "__main__":
    main()
