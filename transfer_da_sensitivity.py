"""
Is the domain-adaptation result of lodo_transfer.py specific to one method or one weight?

Starting from the same saved source models, two further unsupervised adaptations are run with the same
number of steps, learning rate and data (input windows of the target's training cells, no target
labels). Both settings were fixed before this script was first run and nothing is selected on the
target:
  dann_weak : the domain-adversarial network with a ten times smaller weight (0.01);
  mmd       : maximum mean discrepancy between source and target representations (multi-bandwidth
              Gaussian kernel, weight 1), the loss used by deep adaptation methods, instead of the
              adversarial loss.

Output: outputs/transfer_da_<D>_seed<s>.npz (same layout as transfer_<D>_seed<s>.npz)
Run:    python transfer_da_sensitivity.py      (after lodo_transfer.py)
"""
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import config
import lodo_transfer as L
from model import build_model, mc_dropout_predict

STEPS, LR = L.DANN_STEPS, 1e-4


def mmd(a, b):
    x = torch.cat([a, b])
    d = torch.cdist(x, x) ** 2
    m = d.detach()[d.detach() > 0].median()
    k = sum(torch.exp(-d / (m * s)) for s in (0.25, 0.5, 1.0, 2.0, 4.0)) / 5
    n = len(a)
    return k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean()


def adapt(model, X, y, Xt, gen, kind):
    dim = L.features(model, X[:2])[1].shape[1]
    disc = nn.Sequential(nn.Linear(dim, 64), nn.ReLU(), nn.Linear(64, 1)).to(L.DEV)
    opt = torch.optim.Adam(list(model.parameters()) + list(disc.parameters()), lr=LR)
    mse, bce = nn.L1Loss(), nn.BCEWithLogitsLoss()
    dy = torch.cat([torch.zeros(64, device=L.DEV), torch.ones(64, device=L.DEV)])
    model.train()
    for s in range(STEPS):
        lam = 2 / (1 + np.exp(-10 * s / STEPS)) - 1
        i = torch.randint(len(X), (64,), device=L.DEV, generator=gen)
        j = torch.randint(len(Xt), (64,), device=L.DEV, generator=gen)
        ps, fs = L.features(model, X[i])
        ft = L.features(model, Xt[j])[1]
        if kind == "mmd":
            reg = lam * mmd(fs, ft)
        else:
            reg = 0.01 * bce(disc(L.Reverse.apply(torch.cat([fs, ft]), lam)).squeeze(-1), dy)
        loss = mse(ps, y[i]) + reg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()


def main():
    df = pd.read_pickle(os.path.join(config.CACHE_DIR, "soh_table.pkl"))
    cache = np.load(os.path.join(config.CACHE_DIR, "processed.npz"), allow_pickle=True)
    for seed in (42, 43, 44):
        for d in L.FIVE:
            pt = os.path.join(config.OUTPUT_DIR, f"transfer_{d}_seed{seed}_source.pt")
            out = os.path.join(config.OUTPUT_DIR, f"transfer_da_{d}_seed{seed}.npz")
            ref = os.path.join(config.OUTPUT_DIR, f"transfer_{d}_seed{seed}.npz")
            if os.path.exists(out) or not (os.path.exists(pt) and os.path.exists(ref)):
                continue
            z = np.load(ref, allow_pickle=True)
            mu, sd = float(z["mu"]), float(z["sd"])
            src, tr, va = L.source_split(df, d)
            Xs, ys = L.windows(src, tr, mu, sd)[:2]
            Xv = L.windows(src, va, mu, sd)[0]
            tgt = df[df.dataset == d]
            Xa, _, _, cella, _ = L.windows(tgt, set(tgt.cell_id), mu, sd)
            assert np.array_equal(cella, z["cell"])
            Xs, ys, Xv, Xa = (torch.tensor(a, device=L.DEV) for a in (Xs, ys, Xv, Xa))
            tc = np.unique(cache["cell_train"][cache["lab_train"] == d])
            tm = torch.tensor(np.isin(cella, tc), device=L.DEV)
            res = {}
            for kind in ("dann_weak", "mmd"):
                torch.manual_seed(seed)
                gen = torch.Generator(device=L.DEV)
                gen.manual_seed(seed)
                model = build_model("full").to(L.DEV)
                model.load_state_dict(torch.load(pt, map_location=L.DEV, weights_only=True))
                adapt(model, Xs, ys, Xa[tm], gen, kind)
                res[kind] = mc_dropout_predict(model, Xa)[0].cpu().numpy() * sd + mu
                res[kind + "_v"] = mc_dropout_predict(model, Xv)[0].cpu().numpy() * sd + mu
            np.savez(out, y=z["y"], cell=z["cell"], y_v=z["y_v"], **res)
            print(f"[da] {d} seed {seed} done", flush=True)


if __name__ == "__main__":
    main()
