"""
Laboratory model on the vehicle fleet without any information about the fleet.

field_check.py standardizes the field windows with the mean and standard deviation of the field
TRAINING vehicles (no validation or test vehicle). That is little information, but it is information
about the target. Here the same laboratory model predicts the same vehicles with the field windows
standardized by the average mean and average standard deviation of the seven laboratory datasets'
training cells, so nothing about the fleet is used before calibration, and the laboratory quantile is
applied in SOH units (the conformal quantile of the pooled laboratory validation errors in SOH units)
as well as in z-units.

For each manufacturer (main split, test vehicles): MAE, coverage, width and interval score in SOH points
with the transferred laboratory quantile, with the field validation vehicles' quantile, and with the
transferred quantile updated online from each vehicle's own errors (online_calibration.py).

Requires: outputs/conformal_groupwise_model.pt, its validation predictions, cache/processed.npz,
          cache/field_processed.npz
Output:   outputs/field_target_free.json
Run:      python field_target_free.py      (CPU, a few minutes)
"""
import json
import os

import numpy as np
import torch

import config
import online_calibration as ON
from interval_metrics import FIELD, fsq, load, metrics
from model import build_model, mc_dropout_predict

O, C = config.OUTPUT_DIR, config.CACHE_DIR


def main():
    torch.set_num_threads(4)
    z = load(f"{C}/field_processed.npz")
    fm, fs = z["soh_mean"].item(), z["soh_std"].item()
    lab = load(f"{C}/processed.npz")
    lm, ls = lab["soh_mean"].item(), lab["soh_std"].item()
    mu, sd = float(np.mean(list(lm.values()))), float(np.mean(list(ls.values())))
    v = load(f"{O}/conformal_groupwise_predictions_val.npz")
    e = np.abs(v["y_val"] - v["mean_pred"])
    q_z = fsq(e)
    q_soh = fsq(e * np.array([ls[d] for d in v["lab_val"]]))
    model = build_model("full")
    model.load_state_dict(torch.load(f"{O}/conformal_groupwise_model.pt", map_location="cpu", weights_only=True))
    err, cell, lab_of = {}, {}, {}
    torch.manual_seed(0)
    for p in ("val", "test"):
        m = np.array([fm[d] for d in z[f"lab_{p}"]])
        s = np.array([fs[d] for d in z[f"lab_{p}"]])
        X = (z[f"X_{p}"][:, :, 0] * s[:, None] + m[:, None] - mu) / sd
        y = z[f"y_{p}"] * s + m
        pred = mc_dropout_predict(model, torch.tensor(X[..., None].astype(np.float32)), batch_size=2048)[0].numpy()
        err[p], cell[p], lab_of[p] = np.abs(y - (pred * sd + mu)), z[f"cell_{p}"], z[f"lab_{p}"]
    out = {"mean": mu, "std": sd, "field_mean": fm, "field_std": fs, "q_lab_z_points": 100 * q_z * sd,
           "q_lab_soh_points": 100 * q_soh, "per_manufacturer": {}}
    for d in FIELD:
        a, b = lab_of["val"] == d, lab_of["test"] == d
        rt, rv = err["test"][b], err["val"][a]
        online = ON.setting(rt, cell["test"][b], q_soh, fsq(rv), ci=True)
        out["per_manufacturer"][d] = {"lab_quantile": metrics(rt, q_soh), "lab_quantile_z": metrics(rt, q_z * sd),
                                      "own": metrics(rt, fsq(rv)), "online": online}
        print(d, {k: {m: round(x, 2) for m, x in w.items()} for k, w in out["per_manufacturer"][d].items() if k != "online"})
        for m in ("transferred", "tracking", "own_history", "own_cells"):
            print("   ", m, {k: (round(x, 2) if isinstance(x, float) else x) for k, x in online[m].items() if k != "recovery"})
    with open(os.path.join(O, "field_target_free.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
