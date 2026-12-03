"""
Leave-one-dataset-out predictors at forecast horizons of 10 and 50 cycles.

horizon_calibration.py transfers only the calibration: its horizon-h predictor was trained on the main
split, which holds cells of every dataset. Here the predictor is also transferred. For each target dataset
D and horizon h, the full model is trained on the other datasets only, exactly as the source model of
lodo_transfer.py (same source cells, one common standardization from the source training cells, same
settings and early stopping on the source validation cells), with the target moved h cycles ahead of the
20-cycle input window. Nothing about D is used in training.

Saved per (D, h): MC-Dropout means on all windows of D and on the source validation windows, in SOH units,
with the cells, the history roughness of every input window, and the cycle order (for the online update).
horizon_lodo_calibration.py analyses them.

Requires: cache/soh_table.pkl
Output:   outputs/lodo_horizon<h>_<D>.npz
Run:      python lodo_horizon.py [--targets RWTH XJTU BIT CALCE] [--horizons 10 50]   (GPU)
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

import config
import preprocessing as P
from lodo_transfer import DEV, fit, source_split
from model import build_model, mc_dropout_predict

TARGETS = ("RWTH", "XJTU", "BIT", "CALCE")
HORIZONS = (10, 50)
SEED = 42


def windows(df, cells, mu, sd, h):
    names = df["dataset"].unique()
    return P.make_windows(df, cells, {d: mu for d in names}, {d: sd for d in names}, horizon=h)


def run(df, target, h):
    out = os.path.join(config.OUTPUT_DIR, f"lodo_horizon{h}_{target}.npz")
    if os.path.exists(out):
        return
    t0 = time.time()
    torch.manual_seed(SEED)
    gen = torch.Generator(device=DEV)
    gen.manual_seed(SEED)
    src, tr, va = source_split(df, target)
    stats = src[src.cell_id.isin(tr)].groupby("dataset")["soh"].agg(["mean", "std"])
    mu, sd = float(stats["mean"].mean()), float(stats["std"].mean())
    Xs, ys = windows(src, tr, mu, sd, h)[:2]
    Xv, yv, labv, cellv, cycv = windows(src, va, mu, sd, h)
    tgt = df[df["dataset"] == target]
    Xa, ya, _, cella, cyca = windows(tgt, set(tgt.cell_id), mu, sd, h)
    t = lambda a: torch.tensor(a, device=DEV)  # noqa: E731
    model = build_model("full").to(DEV)
    fit(model, t(Xs), t(ys), t(Xv), t(yv), config.LEARNING_RATE, config.NUM_EPOCHS, config.PATIENCE, gen,
        f"{target} h={h} source")
    predict = lambda X: mc_dropout_predict(model, t(X))[0].cpu().numpy() * sd + mu  # noqa: E731
    rough = lambda X: np.mean(np.abs(np.diff(X[:, :, 0], axis=1)), axis=1) * sd  # noqa: E731
    np.savez(out, y=ya * sd + mu, pred=predict(Xa), cell=cella, cyc=cyca[:, 0], rough=rough(Xa),
             y_v=yv * sd + mu, pred_v=predict(Xv), lab_v=labv, cell_v=cellv, cyc_v=cycv[:, 0], rough_v=rough(Xv),
             last=Xa[:, -1, 0] * sd + mu, last_v=Xv[:, -1, 0] * sd + mu, horizon=h)
    print(f"[lodo_horizon] {target} h={h} done in {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=list(TARGETS))
    ap.add_argument("--horizons", nargs="+", type=int, default=list(HORIZONS))
    a = ap.parse_args()
    df = pd.read_pickle(os.path.join(config.CACHE_DIR, "soh_table.pkl"))
    for h in a.horizons:
        for d in a.targets:
            run(df, d, h)


if __name__ == "__main__":
    main()
