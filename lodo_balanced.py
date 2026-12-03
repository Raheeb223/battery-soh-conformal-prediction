"""
Dataset-balanced training baseline for the leave-one-dataset-out experiment.

The training windows of the source datasets are dominated by MIT and RWTH, whose cells are long. Here the
source-only model of lodo_transfer.py is retrained with every source dataset weighted equally: each epoch
draws as many windows as the source training set holds, with replacement, each window with probability
proportional to 1 / (windows of its dataset); early stopping uses the mean over source datasets of their
validation L1 loss. Everything else (cells, standardization, architecture, settings) is that of
lodo_transfer.py, so the comparison isolates the training balance.

Output: outputs/transfer_balanced_<D>_seed<s>.npz (keys y, last, cell, lab_v, cell_v, y_v, mu, sd, source,
        source_v, as in lodo_transfer.py)
Run:    python lodo_balanced.py [--seeds 42]     (GPU; about ten minutes per target)
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import config
from lodo_transfer import DEV, source_split, windows
from model import build_model, mc_dropout_predict

TARGETS = ("MIT", "RWTH", "XJTU", "BIT", "CALCE", "Oxford", "NASA")


def fit_balanced(model, X, y, lab, Xv, yv, labv, gen, name):
    opt, crit = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE), nn.L1Loss()
    names, counts = np.unique(lab, return_counts=True)
    w = torch.tensor(1.0 / counts[np.searchsorted(names, lab)], device=DEV, dtype=torch.float32)
    vgroups = [torch.tensor(np.flatnonzero(labv == g), device=DEV) for g in np.unique(labv)]
    best, wait, state = float("inf"), 0, None
    for ep in range(1, config.NUM_EPOCHS + 1):
        model.train()
        p = torch.multinomial(w, len(X), replacement=True, generator=gen)
        for i in range(0, len(X), config.BATCH_SIZE):
            b = p[i:i + config.BATCH_SIZE]
            opt.zero_grad(set_to_none=True)
            crit(model(X[b])[0], y[b]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.cat([model(Xv[i:i + 8192])[0] for i in range(0, len(Xv), 8192)])
            v = float(np.mean([crit(pv[g], yv[g]).item() for g in vgroups]))
        if v < best:
            best, wait, state = v, 0, {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            wait += 1
            if wait >= config.PATIENCE:
                break
    model.load_state_dict(state)
    print(f"  [{name}] epochs {ep} best balanced val {best:.5f}", flush=True)


def run(df, target, seed):
    out = os.path.join(config.OUTPUT_DIR, f"transfer_balanced_{target}_seed{seed}.npz")
    if os.path.exists(out):
        return
    t0 = time.time()
    torch.manual_seed(seed)
    gen = torch.Generator(device=DEV)
    gen.manual_seed(seed)
    src, tr, va = source_split(df, target)
    stats = src[src.cell_id.isin(tr)].groupby("dataset")["soh"].agg(["mean", "std"])
    mu, sd = float(stats["mean"].mean()), float(stats["std"].mean())
    Xs, ys, labs, _, _ = windows(src, tr, mu, sd)
    Xv, yv, labv, cellv, _ = windows(src, va, mu, sd)
    tgt = df[df["dataset"] == target]
    Xa, ya, _, cella, _ = windows(tgt, set(tgt.cell_id), mu, sd)
    t = lambda a: torch.tensor(a, device=DEV)  # noqa: E731
    model = build_model("full").to(DEV)
    fit_balanced(model, t(Xs), t(ys), np.asarray(labs), t(Xv), t(yv), np.asarray(labv), gen, f"{target} {seed} balanced")
    predict = lambda X: mc_dropout_predict(model, t(X))[0].cpu().numpy() * sd + mu  # noqa: E731
    np.savez(out, y=ya * sd + mu, last=Xa[:, -1, 0] * sd + mu, cell=cella, lab_v=labv, cell_v=cellv,
             y_v=yv * sd + mu, mu=mu, sd=sd, source=predict(Xa), source_v=predict(Xv))
    print(f"[balanced] {target} seed {seed} done in {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--targets", nargs="+", default=list(TARGETS))
    a = ap.parse_args()
    df = pd.read_pickle(os.path.join(config.CACHE_DIR, "soh_table.pkl"))
    for s in a.seeds:
        for d in a.targets:
            run(df, d, s)


if __name__ == "__main__":
    main()
