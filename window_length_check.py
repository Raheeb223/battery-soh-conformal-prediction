"""
Do the main findings depend on the 20-cycle input window?

experiments.py trains the same network on input windows of 10, 20, 30, and 50 cycles (window_<w>_model.pt)
but saves test predictions only. For each window length this script

  1. predicts the validation windows with the saved model (MC-Dropout, as generate_val_predictions.py;
     saved to outputs/window_<w>_predictions_val.npz and reused on a rerun);
  2. calibrates each dataset on its own validation cells (groupwise, all windows) and on one window in w
     per cell (no two input windows of a cell overlap), and reports test coverage over windows, the
     spread of coverage over test cells (minimum, 10th percentile, share of cells below 80%);
  3. fits log q = a + b log(noise) over the seven datasets (noise: mean absolute cycle-to-cycle SOH change
     in the validation input windows, as in label_free_transfer.py), with the leave-one-dataset-out factor;
  4. evaluates the error-scale law on every dataset pair: the coverage of B's test windows at A's quantile
     against G(q_A / q_B), G estimated without B.

Output: outputs/window_length_check.json
Run:    python window_length_check.py      (GPU if available; after experiments.py)
"""
import json
import os

import numpy as np
import torch
from scipy.stats import spearmanr

import config
from interval_metrics import DATASETS, fsq
from model import build_model, mc_dropout_predict

O, C = config.OUTPUT_DIR, config.CACHE_DIR
WINDOWS = (10, 20, 30, 50)


def cache_path(w):
    return os.path.join(C, "processed.npz" if w == config.INPUT_WINDOW else f"processed_w{w}.npz")


def val_predictions(w, data):
    path = os.path.join(O, f"window_{w}_predictions_val.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        assert np.array_equal(z["y_val"], data["y_val"])
        return z["mean_pred"]
    torch.manual_seed(config.RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model("full").to(device)
    model.load_state_dict(torch.load(os.path.join(O, f"window_{w}_model.pt"), map_location=device, weights_only=True))
    model.eval()
    mean, std = mc_dropout_predict(model, torch.tensor(data["X_val"]).to(device))
    mean = mean.cpu().numpy()
    np.savez(path, y_val=data["y_val"], mean_pred=mean, mc_std=std.cpu().numpy(), lab_val=data["lab_val"],
             cell_val=data["cell_val"])
    return mean


def thin(cells, start, k):
    """Mask keeping one window in k per cell, in order of the window's first cycle."""
    keep = np.zeros(len(cells), bool)
    for c in np.unique(cells):
        i = np.flatnonzero(cells == c)
        keep[i[np.argsort(start[i], kind="stable")][::k]] = True
    return keep


def r2(y, p):
    return 1 - float(np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def one_window(w):
    data = np.load(cache_path(w), allow_pickle=True)
    t = np.load(os.path.join(O, f"window_{w}_predictions.npz"), allow_pickle=True)
    assert np.array_equal(t["y_test"], data["y_test"])
    pv = val_predictions(w, data)
    std = data["soh_std"].item()
    per, scaled, R = {}, {}, {}
    for d in DATASETS:
        mv, mt = data["lab_val"] == d, data["lab_test"] == d
        rv = np.abs(data["y_val"][mv] - pv[mv]) * std[d]
        rt = np.abs(t["y_test"][mt] - t["mean_pred"][mt]) * std[d]
        cv, ct = data["cell_val"][mv], t["cell_test"][mt]
        q = fsq(rv)
        q_thin = fsq(rv[thin(cv, data["window_cycle_indices_val"][mv][:, 0], w)])
        cell_cov = np.array([100 * np.mean(rt[ct == c] <= q) for c in np.unique(ct)])
        noise = float(np.mean(np.abs(np.diff(data["X_val"][mv][:, :, 0] * std[d], axis=1))))
        per[d] = {"n_val_cells": int(len(np.unique(cv))), "n_test_cells": int(len(cell_cov)),
                  "mae": 100 * float(np.mean(rt)), "q": 100 * q, "noise": 100 * noise,
                  "coverage": 100 * float(np.mean(rt <= q)), "coverage_thinned": 100 * float(np.mean(rt <= q_thin)),
                  "q_thinned_over_q": q_thin / q,
                  "cell_coverage_min": float(cell_cov.min()), "cell_coverage_p10": float(np.percentile(cell_cov, 10)),
                  "cell_share_below_80": 100 * float(np.mean(cell_cov < 80))}
        scaled[d], R[d] = np.sort(rt / q), (q, rt)
    # history noise -> error scale
    x = np.log([per[d]["noise"] for d in DATASETS])
    y = np.log([per[d]["q"] for d in DATASETS])
    b = np.polyfit(x, y, 1)
    loo = [np.polyval(np.polyfit(np.delete(x, i), np.delete(y, i), 1), x[i]) - y[i] for i in range(len(x))]
    noise_fit = {"slope": float(b[0]), "r2": r2(y, np.polyval(b, x)), "spearman": float(spearmanr(x, y)[0]),
                 "loo_factor": float(np.exp(np.mean(np.abs(loo)))), "loo_factor_max": float(np.exp(np.max(np.abs(loo))))}
    # error-scale law on dataset pairs
    cov, pred = [], []
    for bname in DATASETS:
        others = [scaled[g] for g in DATASETS if g != bname]
        for a in DATASETS:
            if a == bname:
                continue
            ratio = R[a][0] / R[bname][0]
            cov.append(100 * np.mean(R[bname][1] <= R[a][0]))
            pred.append(100 * np.mean([np.searchsorted(e, ratio, side="right") / len(e) for e in others]))
    cov, pred = np.array(cov), np.array(pred)
    law = {"n": len(cov), "r2": r2(cov, pred), "mae": float(np.mean(np.abs(cov - pred))),
           "coverage_min": float(cov.min()), "coverage_max": float(cov.max())}
    c = [per[d]["coverage"] for d in DATASETS]
    ct = [per[d]["coverage_thinned"] for d in DATASETS]
    return {"per_dataset": per, "noise_fit": noise_fit, "law": law,
            "own_coverage_range": [min(c), max(c)], "thinned_coverage_range": [min(ct), max(ct)],
            "mae_mean_over_datasets": float(np.mean([per[d]["mae"] for d in DATASETS]))}


def main():
    out = {str(w): one_window(w) for w in WINDOWS}
    with open(os.path.join(O, "window_length_check.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    for w, v in out.items():
        print(w, "law", {k: round(x, 3) for k, x in v["law"].items()}, "noise", {k: round(x, 3) for k, x in v["noise_fit"].items()})
        print("   own", [round(x, 1) for x in v["own_coverage_range"]], "thinned", [round(x, 1) for x in v["thinned_coverage_range"]])
        for d, p in v["per_dataset"].items():
            print(f"   {d:7s} cov {p['coverage']:5.1f} thin {p['coverage_thinned']:5.1f} cellmin {p['cell_coverage_min']:5.1f} "
                  f"p10 {p['cell_coverage_p10']:5.1f} q {p['q']:.3f} noise {p['noise']:.3f}")


if __name__ == "__main__":
    main()
