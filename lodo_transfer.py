"""
Leave-one-dataset-out on one common physical scale, with transfer-learning baselines.

Every dataset is standardized with ONE mean and ONE standard deviation, the averages over the source
datasets of their training-cell means and standard deviations. Nothing about the target is used, and
all errors and widths are SOH errors on one scale.

For each target dataset D and training seed:
  source   : the full model trained on the other six datasets only (early stopping on their
             validation cells, same settings as the main model);
  dann     : domain-adversarial adaptation (Ganin et al. 2016) of the source model with the INPUT
             windows of D's training cells, no target labels used; fixed length, nothing selected on D;
  ft_few / ft_all : fine-tuning on the labelled windows of 3 / all training cells of D. A fifth of
             these cells (at least one) is used for early stopping.
D's validation cells are used for calibration only and D's test cells for testing only. Validation
predictions of the source datasets are saved for the "other datasets" quantile. All predictions are
MC-Dropout means. Arrays are saved in SOH units; lodo_transfer_summary.py analyses them.

Requires: cache/soh_table.pkl (preprocessing.py), cache/processed.npz
Output:   outputs/transfer_<D>_seed<s>.npz, outputs/transfer_<D>_seed<s>_source.pt
Run:      python lodo_transfer.py --targets XJTU BIT --seeds 42 43 44
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import config
import preprocessing as P
from model import build_model, mc_dropout_predict

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FIVE = ["MIT", "RWTH", "XJTU", "BIT", "CALCE"]
DANN_STEPS, DANN_WEIGHT, FT_LR, FT_EPOCHS, FT_PATIENCE, N_FEW = 6000, 0.1, 1e-4, 50, 8, 3


def source_split(df, target):
    """Source train/validation cells: all cells of every other dataset, split per dataset 85/15 after a
    shuffle with RandomState(RANDOM_SEED). No cell of the target is used."""
    src = df[df["dataset"] != target]
    rng = np.random.RandomState(config.RANDOM_SEED)
    tr, va = [], []
    for _, g in src[["dataset", "cell_id"]].drop_duplicates().groupby("dataset"):
        ids = g["cell_id"].tolist()
        rng.shuffle(ids)
        n = max(1, round(len(ids) * 0.15))
        va += ids[:n]
        tr += ids[n:]
    return src, set(tr), set(va)


def windows(df, cells, mu, sd):
    names = df["dataset"].unique()
    return P.make_windows(df, cells, {d: mu for d in names}, {d: sd for d in names})


def fit(model, X, y, Xv, yv, lr, epochs, patience, gen, name):
    opt, crit = torch.optim.Adam(model.parameters(), lr=lr), nn.L1Loss()
    best, wait, state = float("inf"), 0, None
    for ep in range(1, epochs + 1):
        model.train()
        p = torch.randperm(len(X), device=DEV, generator=gen)
        for i in range(0, len(X), config.BATCH_SIZE):
            b = p[i:i + config.BATCH_SIZE]
            opt.zero_grad(set_to_none=True)
            crit(model(X[b])[0], y[b]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.cat([model(Xv[i:i + 8192])[0] for i in range(0, len(Xv), 8192)])
            v = crit(pv, yv).item()
        if v < best:
            best, wait, state = v, 0, {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(state)
    print(f"  [{name}] epochs {ep} best val {best:.5f}", flush=True)


class Reverse(torch.autograd.Function):
    """Gradient reversal layer."""
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def features(model, x):
    """(prediction, pooled representation that enters the regression head)."""
    store = []
    h = model.head.register_forward_pre_hook(lambda m, i: store.append(i[0]))
    out = model(x)[0]
    h.remove()
    return out, store[0]


def dann(model, X, y, Xt, gen):
    dim = features(model, X[:2])[1].shape[1]
    disc = nn.Sequential(nn.Linear(dim, 64), nn.ReLU(), nn.Linear(64, 1)).to(DEV)
    opt = torch.optim.Adam(list(model.parameters()) + list(disc.parameters()), lr=1e-4)
    mse, bce = nn.L1Loss(), nn.BCEWithLogitsLoss()
    dy = torch.cat([torch.zeros(64, device=DEV), torch.ones(64, device=DEV)])
    model.train()
    for s in range(DANN_STEPS):
        lam = 2 / (1 + np.exp(-10 * s / DANN_STEPS)) - 1   # schedule of Ganin et al.
        i = torch.randint(len(X), (64,), device=DEV, generator=gen)
        j = torch.randint(len(Xt), (64,), device=DEV, generator=gen)
        ps, fs = features(model, X[i])
        ft = features(model, Xt[j])[1]
        dl = disc(Reverse.apply(torch.cat([fs, ft]), lam)).squeeze(-1)
        loss = mse(ps, y[i]) + DANN_WEIGHT * bce(dl, dy)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def run(df, main, target, seed):
    out_path = os.path.join(config.OUTPUT_DIR, f"transfer_{target}_seed{seed}.npz")
    if os.path.exists(out_path):
        return
    t0 = time.time()
    torch.manual_seed(seed)
    gen = torch.Generator(device=DEV)
    gen.manual_seed(seed)
    src, tr, va = source_split(df, target)
    stats = src[src.cell_id.isin(tr)].groupby("dataset")["soh"].agg(["mean", "std"])
    mu, sd = float(stats["mean"].mean()), float(stats["std"].mean())
    tensor = lambda a: torch.tensor(a, device=DEV)  # noqa: E731
    Xs, ys = windows(src, tr, mu, sd)[:2]
    Xv, yv, labv, cellv, _ = windows(src, va, mu, sd)
    tgt = df[df["dataset"] == target]
    Xa, ya, _, cella, _ = windows(tgt, set(tgt.cell_id), mu, sd)
    Xs, ys, Xvt, yvt, Xat, yat = map(tensor, (Xs, ys, Xv, yv, Xa, ya))

    model = build_model("full").to(DEV)
    pt = os.path.join(config.OUTPUT_DIR, f"transfer_{target}_seed{seed}_source.pt")
    if os.path.exists(pt):
        model.load_state_dict(torch.load(pt, map_location=DEV, weights_only=True))
    else:
        fit(model, Xs, ys, Xvt, yvt, config.LEARNING_RATE, config.NUM_EPOCHS, config.PATIENCE, gen,
            f"{target} {seed} source")
        torch.save(model.state_dict(), pt)
    base = {k: v.clone() for k, v in model.state_dict().items()}

    def predict(X):
        return mc_dropout_predict(model, X)[0].cpu().numpy() * sd + mu

    res = {"y": ya * sd + mu, "last": Xa[:, -1, 0] * sd + mu, "cell": cella, "lab_v": labv,
           "cell_v": cellv, "y_v": yv * sd + mu, "mu": mu, "sd": sd}
    res["source"], res["source_v"] = predict(Xat), predict(Xvt)
    tc = np.unique(main["cell_train"][main["lab_train"] == target])
    if target in FIVE:
        dann(model, Xs, ys, Xat[tensor(np.isin(cella, tc))], gen)
        res["dann"], res["dann_v"] = predict(Xat), predict(Xvt)
    rng = np.random.RandomState(seed)
    for name, k in (("ft_few", N_FEW), ("ft_all", len(tc))):
        pick = rng.permutation(tc)[:min(k, len(tc))]
        n_stop = max(1, round(0.2 * len(pick)))
        a, b = tensor(np.isin(cella, pick[n_stop:])), tensor(np.isin(cella, pick[:n_stop]))
        model.load_state_dict(base)
        fit(model, Xat[a], yat[a], Xat[b], yat[b], FT_LR, FT_EPOCHS, FT_PATIENCE, gen, f"{target} {seed} {name}")
        res[name] = predict(Xat)
    np.savez(out_path, **res)
    print(f"[transfer] {target} seed {seed} done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="*", default=["XJTU", "BIT", "RWTH", "MIT", "CALCE", "Oxford", "NASA"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 43, 44])
    a = ap.parse_args()
    df = pd.read_pickle(os.path.join(config.CACHE_DIR, "soh_table.pkl"))
    main = np.load(os.path.join(config.CACHE_DIR, "processed.npz"), allow_pickle=True)
    for s in a.seeds:
        for t in a.targets:
            run(df, main, t, s)
