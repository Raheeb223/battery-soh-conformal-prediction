"""
External test of the label-free calibration rule on a dataset that nothing in this repository was
fitted on: HUST, 77 LFP/graphite cells (hust_loader.py).

The rule was frozen before the HUST files were opened (outputs/label_free_law_frozen.json, with its
SHA-256 checked here); nothing is refitted. The main laboratory model (outputs/
conformal_groupwise_model.pt) is applied unchanged, with the SOH standardisation of its training cells.

Protocol. HUST cells are split at random into a labelled half (used ONLY for the reference that needs
target labels: HUST's own conformal quantile) and a test half; 20 random splits. On the test cells:
  label-free : q = exp(a + b log noise), noise = mean |cycle-to-cycle SOH change| in the test cells'
               input windows (no target values);
  guarded    : label-free times the frozen guard margin;
  pooled     : the pooled 90% quantile of the laboratory validation errors (what is usually done);
  per source : each laboratory dataset's own quantile used as is;
  own        : HUST's own quantile from the labelled half (needs labelled HUST cells).
Coverage of the 90% interval, width (SOH points) and interval score; cell-bootstrap 95% intervals
for the main split of cells. Also the error-scale law: coverage predicted from the ratio q / q_own; and the full protocol on the
test cells, each cell run on its own in time order: quantile tracking (online_calibration.py) started
from the guarded label-free half-width, and from the pooled laboratory quantile.

The same protocol, unchanged, is the second external test on the Tongji dataset (tongji_loader.py; NCA,
NCM, and NCM+NCA cells at 25-45 degC), whose plan was recorded in outputs/external2_plan.json before its
files were downloaded. For it, the analysis is also repeated within each chemistry-temperature group
(the group then being the population: noise, own quantile, and protocol from that group's cells only).

Output: outputs/external_validation.json (HUST) or outputs/external_validation_tongji.json
Run:    python external_validation.py [--dataset hust|tongji]   (GPU or CPU; after freeze_label_free_law.py)
"""
import argparse
import hashlib
import json
import os

import numpy as np
import torch

import config
import hust_loader
import preprocessing
import tongji_loader
from interval_metrics import DATASETS, files, fsq, load, residuals
from model import build_model, mc_dropout_predict
from online_calibration import evaluate, run_cell

O = config.OUTPUT_DIR
FROZEN = os.path.join(O, "label_free_law_frozen.json")
MODEL = os.path.join(O, "conformal_groupwise_model.pt")
DATASETS_EXT = {"hust": (hust_loader, "HUST", "external_hust_predictions.npz", "external_validation.json"),
                "tongji": (tongji_loader, "TONGJI", "external_tongji_predictions.npz", "external_validation_tongji.json")}
LOADER, NAME, PRED, OUT = hust_loader, "HUST", os.path.join(O, "external_hust_predictions.npz"), "external_validation.json"
N_SPLITS, N_BOOT, ALPHA = 20, config.N_BOOT, 0.1


def frozen_rule():
    law = json.load(open(FROZEN))
    sha = law.pop("sha256")
    assert hashlib.sha256(json.dumps(law, sort_keys=True).encode()).hexdigest() == sha, "frozen rule was changed"
    return law, sha


def predictions():
    """MC-Dropout predictions of the main laboratory model on every window of the external dataset (SOH units)."""
    if os.path.exists(PRED):
        return dict(np.load(PRED, allow_pickle=True))
    df = preprocessing.add_soh(LOADER.load_all())
    main = load(files(42)[0])
    mean, std = float(main["soh_mean"].item()["MIT"]), float(main["soh_std"].item()["MIT"])
    assert all(abs(v - mean) < 1e-9 for v in main["soh_mean"].item().values()), "one common scale expected"
    cells = set(df["cell_id"])
    X, y, _, cell, cyc = preprocessing.make_windows(df, cells, {NAME: mean}, {NAME: std})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model("full").to(device)
    model.load_state_dict(torch.load(MODEL, map_location=device, weights_only=True))
    model.eval()
    torch.manual_seed(0)
    mu, _ = mc_dropout_predict(model, torch.tensor(X).to(device))
    out = {"y": y * std + mean, "pred": mu.cpu().numpy() * std + mean, "x": X[:, :, 0] * std + mean,
           "cell": cell, "cycle": cyc[:, -1]}
    np.savez(PRED, **out)
    return out


def noise(x):
    return float(np.mean(np.abs(np.diff(x, axis=1))))


def metrics(r, q):
    return {"coverage": 100 * float(np.mean(r <= q)), "width": 200 * q,
            "interval_score": 100 * float(np.mean(2 * q + (2 / ALPHA) * np.maximum(r - q, 0)))}


def cell_boot(r, cell, q, rng):
    """95% cell-bootstrap interval of coverage (whole cells resampled)."""
    u = np.unique(cell)
    idx = {c: np.flatnonzero(cell == c) for c in u}
    cov = []
    for _ in range(N_BOOT):
        pick = np.concatenate([idx[c] for c in rng.choice(u, len(u))])
        cov.append(100 * np.mean(r[pick] <= q))
    return [float(np.percentile(cov, 2.5)), float(np.percentile(cov, 97.5))]


def main():
    law, sha = frozen_rule()
    P = predictions()
    r = np.abs(P["y"] - P["pred"])
    R = residuals(42)
    q_src = {d: fsq(R[d]["rv"]) for d in DATASETS}
    lab = load(files(42)[1])
    main_c = load(files(42)[0])
    std = main_c["soh_std"].item()
    q_pool = fsq(np.abs(lab["y_val"] - lab["mean_pred"]) * std["MIT"])
    cells = np.unique(P["cell"])
    rng = np.random.default_rng(0)
    runs = []
    for s in range(N_SPLITS):
        perm = rng.permutation(cells)
        cal, test = perm[: len(perm) // 2], perm[len(perm) // 2:]
        mc, mt = np.isin(P["cell"], cal), np.isin(P["cell"], test)
        rt = r[mt]
        n = noise(P["x"][mt])
        q_free = float(np.exp(law["intercept"] + law["slope"] * np.log(n)))
        q_own = fsq(r[mc])
        row = {"split": s, "noise": n, "q_own": q_own, "q_label_free": q_free, "q_pooled": q_pool,
               "label_free": metrics(rt, q_free), "guarded": metrics(rt, q_free * law["guard_margin"]),
               "pooled": metrics(rt, q_pool), "own": metrics(rt, q_own),
               "per_source": {d: metrics(rt, q)["coverage"] for d, q in q_src.items()}}
        if s == 0:
            b = np.random.default_rng(1)
            row["boot"] = {k: cell_boot(rt, P["cell"][mt], q, b) for k, q in
                           (("label_free", q_free), ("guarded", q_free * law["guard_margin"]),
                            ("pooled", q_pool), ("own", q_own))}
        runs.append(row)
    keys = ("label_free", "guarded", "pooled", "own")
    summ = {k: {m: float(np.mean([x[k][m] for x in runs])) for m in ("coverage", "width", "interval_score")}
            for k in keys}
    for k in keys:
        c = [x[k]["coverage"] for x in runs]
        summ[k]["coverage_min"], summ[k]["coverage_max"] = float(min(c)), float(max(c))
    summ["label_free"]["width_over_own"] = float(np.mean([x["q_label_free"] / x["q_own"] for x in runs]))
    summ["pooled"]["width_over_own"] = float(np.mean([x["q_pooled"] / x["q_own"] for x in runs]))
    summ["per_source"] = {d: float(np.mean([x["per_source"][d] for x in runs])) for d in DATASETS}
    summ["noise"] = float(np.mean([x["noise"] for x in runs]))
    summ["mae_points"] = 100 * float(np.mean(r))
    summ["persistence_mae_points"] = 100 * float(np.mean(np.abs(P["y"] - P["x"][:, -1])))
    # error-scale law: coverage predicted from q / q_own with the curve G of transfer_law.json
    tl = json.load(open(os.path.join(O, "transfer_law.json")))
    gx, gy = np.array(tl["curve"]["x"]), np.array(tl["curve"]["G"])
    pred, obs = [], []
    for x in runs:
        qs = {"label_free": x["q_label_free"], "guarded": x["q_label_free"] * law["guard_margin"],
              "pooled": x["q_pooled"], **{d: q_src[d] for d in DATASETS}}
        for k, q in qs.items():
            pred.append(float(np.interp(q / x["q_own"], gx, gy)))
            obs.append(x[k]["coverage"] if k in keys else x["per_source"][k])
    pred, obs = np.array(pred), np.array(obs)
    inform = obs < 99  # pairs that are not saturated at full coverage
    summ["law"] = {"n": int(len(obs)), "mae_law": float(np.mean(np.abs(pred - obs))),
                   "mae_nominal": float(np.mean(np.abs(obs - 90))),
                   "n_unsaturated": int(inform.sum()),
                   "mae_law_unsaturated": float(np.mean(np.abs(pred - obs)[inform])),
                   "mae_nominal_unsaturated": float(np.mean(np.abs(obs - 90)[inform])),
                   "label_free_pred": float(np.mean([p for p, k in zip(pred, range(len(pred))) if k % 10 == 0])),
                   "guarded_pred": float(np.mean([p for p, k in zip(pred, range(len(pred))) if k % 10 == 1])),
                   "pooled_pred": float(np.mean([p for p, k in zip(pred, range(len(pred))) if k % 10 == 2]))}
    # protocol on split 0's test cells: tracking from the guarded label-free start and from the pooled quantile
    x0 = runs[0]
    perm = np.random.default_rng(0).permutation(cells)   # the first split of the loop above
    test0 = perm[len(perm) // 2:]
    seq = {c: r[P["cell"] == c] for c in test0}
    proto = {}
    for name, q0 in (("guarded", x0["q_label_free"] * law["guard_margin"]), ("pooled", q_pool)):
        qt = {c: run_cell(seq[c], q0)["tracking"] for c in test0}
        proto[f"{name}_track"] = evaluate(seq, qt)
        proto[f"{name}_track"]["per_cell"] = [{"cell": str(c), "windows": int(len(seq[c])),
                                               "coverage": 100 * float(np.mean(seq[c] <= qt[c]))} for c in test0]
        proto[f"{name}_fixed"] = evaluate(seq, {c: np.full(len(seq[c]), q0) for c in test0})
    out = {"frozen_sha256": sha, "protocol": proto, "n_cells": int(len(cells)), "n_windows": int(len(r)), "n_splits": N_SPLITS,
           "summary": summ, "boot_split0": runs[0]["boot"], "runs": runs}
    if NAME == "TONGJI":
        out["groups"] = by_group(P, r, law, q_pool, cells)
    with open(os.path.join(O, OUT), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"cells {len(cells)}, windows {len(r)}, MAE {summ['mae_points']:.3f} points "
          f"(persistence {summ['persistence_mae_points']:.3f}), noise {summ['noise']:.5f}")
    for k in keys:
        print(f"{k:10s}", {m: round(v, 3) for m, v in summ[k].items()}, out["boot_split0"][k])
    print("per source", {d: round(v, 1) for d, v in summ["per_source"].items()})
    print("law", {k: round(v, 2) for k, v in summ["law"].items()})
    for k, v in proto.items():
        print(k, {a: round(b, 2) for a, b in v.items() if isinstance(b, float)})


def by_group(P, r, law, q_pool, cells):
    """The same analysis within each chemistry-temperature group of the Tongji cells (group = population)."""
    grp = {c: "{} {}C".format(*tongji_loader.condition(str(c))[:2]) for c in cells}
    out = {}
    for g in sorted(set(grp.values())):
        gc = np.array([c for c in cells if grp[c] == g])
        if len(gc) < 4:
            out[g] = {"n_cells": int(len(gc)), "skipped": "fewer than 4 cells"}
            continue
        rng = np.random.default_rng(0)
        runs = []
        for s in range(N_SPLITS):
            perm = rng.permutation(gc)
            cal, test = perm[: len(perm) // 2], perm[len(perm) // 2:]
            mc, mt = np.isin(P["cell"], cal), np.isin(P["cell"], test)
            rt, n = r[mt], noise(P["x"][mt])
            q_free, q_own = float(np.exp(law["intercept"] + law["slope"] * np.log(n))), fsq(r[mc])
            runs.append({"noise": n, "q_own": q_own, "q_free": q_free,
                         "label_free": metrics(rt, q_free), "guarded": metrics(rt, q_free * law["guard_margin"]),
                         "pooled": metrics(rt, q_pool), "own": metrics(rt, q_own)})
        perm = np.random.default_rng(0).permutation(gc)
        test0 = perm[len(perm) // 2:]
        seq = {c: r[P["cell"] == c] for c in test0}
        q0 = runs[0]["q_free"] * law["guard_margin"]
        track = evaluate(seq, {c: run_cell(seq[c], q0)["tracking"] for c in test0})
        out[g] = {"n_cells": int(len(gc)), "noise": float(np.mean([x["noise"] for x in runs])),
                  "F": float(np.mean([x["q_own"] / x["q_free"] for x in runs])),
                  **{k: {m: float(np.mean([x[k][m] for x in runs])) for m in ("coverage", "width", "interval_score")}
                     for k in ("label_free", "guarded", "pooled", "own")},
                  "guarded_track": {k: track[k] for k in ("coverage", "cell_coverage_min", "first", "interval_score")}}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DATASETS_EXT), default="hust")
    a = ap.parse_args()
    LOADER, NAME, PRED, OUT = DATASETS_EXT[a.dataset]
    PRED = os.path.join(O, PRED)
    main()
