"""
A direct test of the claim that the operating condition, not ageing, sets the error scale.

Batches 3, 4, and 5 of XJTU repeat a reference discharge between discharges at other currents and cut-off
voltages (xjtu_loader.py). The same cells therefore give two series:
  reference : only the reference discharges (the series used everywhere else);
  mixed     : every discharge of the batch, in the order it happened.
The ageing is the same; only the condition under which capacity is measured differs. The main model of each
split predicts both series of XJTU's validation and test cells of these batches. The half-width is the 90%
conformal quantile of the validation cells' reference errors, and, for comparison, of their mixed errors.
Reported per split and averaged: 90% quantile of the errors on both series, coverage of the reference
half-width on both, coverage of the mixed half-width on the mixed series, and the same for persistence.

Requires: cache/processed*.npz, outputs/{conformal,split<s>}_groupwise_model.pt
Output:   outputs/operating_condition_test.json
Run:      python operating_condition_test.py
"""
import json
import os

import numpy as np
import torch

import config
import preprocessing as P
import xjtu_loader
from interval_metrics import SPLITS, files, fsq, load
from model import build_model, mc_dropout_predict

O = config.OUTPUT_DIR


def series(mixed):
    d = xjtu_loader.load_all(mixed=mixed)
    d = d[d["cell_id"].str.contains("Batch-[345]")]
    return P.add_soh(d[P.CANONICAL_COLUMNS].copy())


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = {"reference": series(False), "mixed": series(True)}
    per = {}
    for s in SPLITS:
        z = load(files(s)[0])
        mu, sd = z["soh_mean"].item(), z["soh_std"].item()
        cells = {p: set(np.unique(z[f"cell_{p}"][z[f"lab_{p}"] == "XJTU"])) for p in ("val", "test")}
        model = build_model("full").to(dev)
        name = "conformal_groupwise" if s == 42 else f"split{s}_groupwise"
        model.load_state_dict(torch.load(f"{O}/{name}_model.pt", map_location=dev, weights_only=True))
        torch.manual_seed(s)
        err, pers, n = {}, {}, {}
        for k, df in data.items():
            for p, c in cells.items():
                X, y, _, cc, _ = P.make_windows(df, c, mu, sd)
                if len(X) == 0:
                    continue
                m = mc_dropout_predict(model, torch.tensor(X, device=dev))[0].cpu().numpy()
                err[k, p], pers[k, p] = (100 * sd["XJTU"] * np.abs(y - a) for a in (m, X[:, -1, 0]))
                n[k, p] = (len(y), len(np.unique(cc)))
        if len(err) < 4:
            continue
        r = {"cells_test": n["reference", "test"][1], "windows_reference": n["reference", "test"][0],
             "windows_mixed": n["mixed", "test"][0]}
        for tag, e in (("model", err), ("persistence", pers)):
            q_ref, q_mix = fsq(e["reference", "val"]), fsq(e["mixed", "val"])
            r[tag] = {"q_reference": q_ref, "q_mixed": q_mix,
                      "mae_reference": float(e["reference", "test"].mean()), "mae_mixed": float(e["mixed", "test"].mean()),
                      "cov_reference_on_reference": 100 * float(np.mean(e["reference", "test"] <= q_ref)),
                      "cov_reference_on_mixed": 100 * float(np.mean(e["mixed", "test"] <= q_ref)),
                      "cov_mixed_on_mixed": 100 * float(np.mean(e["mixed", "test"] <= q_mix)),
                      "cov_mixed_on_reference": 100 * float(np.mean(e["reference", "test"] <= q_mix))}
        per[str(s)] = r
    mean = {t: {k: float(np.mean([v[t][k] for v in per.values()])) for k in next(iter(per.values()))[t]}
            for t in ("model", "persistence")}
    for t in mean:
        mean[t]["scale_ratio"] = mean[t]["q_mixed"] / mean[t]["q_reference"]
    res = {"per_split": per, "mean": mean, "n_splits": len(per)}
    with open(os.path.join(O, "operating_condition_test.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(mean, indent=1))


if __name__ == "__main__":
    main()
