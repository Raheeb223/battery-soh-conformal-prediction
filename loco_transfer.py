"""
Leave one CHEMISTRY out (round 10): does the label-free start transfer to a cathode chemistry that neither
the predictor nor the start rule has seen?

The datasets are grouped by the cathode chemistry their sources document:
  LFP       : MIT (lab); HUST (external)
  NMC/NCM   : RWTH, XJTU (lab); Tongji (external; NCA, NCM, and blended cells)
  LCO       : CALCE, Oxford (lab; Oxford LCO/NCO)
BIT and NASA do not document the cathode and are never held out; they are always in the source.

For each held-out group G and seed, the full model is trained on the other laboratory datasets only, exactly
as lodo_transfer.py trains its source model (one common standardization from the source training cells, the
same 85/15 source split per dataset, settings, and early stopping), but with every dataset of G removed.
It then predicts every cell of every dataset of G, laboratory and external. The roughness rule
(log q = a + b log nu) and its margin are fitted on the source datasets' validation cells under this model
(label_free_transfer.fit), so nothing of G, labelled or not, enters the predictor or the rule. Each target
dataset is scored with noise_start_online.one: pooled quantile fixed and updated online, roughness start
fixed and updated online (the method of the paper), and the leave-one-cell-out quantile of the dataset's
own other cells (needs labels; reference). External datasets are scored on all their cells (no halves are
needed: nothing is fitted on them).

Output: outputs/loco_<G>_<D>_seed<s>.npz (predictions, SOH units), outputs/loco_transfer.json
Run:    python loco_transfer.py [--seeds 42 43 44]      (GPU)
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

import config
from lodo_transfer import DEV, fit, windows
from model import build_model, mc_dropout_predict
from noise_start_online import first_noise_by_cell, one
from online_calibration import average

O = config.OUTPUT_DIR
GROUPS = {"LFP": (["MIT"], ["HUST"]), "NMC": (["RWTH", "XJTU"], ["Tongji"]), "LCO": (["CALCE", "Oxford"], [])}
EXTERNAL = {"HUST": "external_hust_predictions.npz", "Tongji": "external_tongji_predictions.npz"}
METHODS = ("pooled_fixed", "pooled_track", "noise_fixed", "noise_track", "own_cells")


def source_split(df, held):
    """As lodo_transfer.source_split, with every dataset of the held-out group removed."""
    src = df[~df["dataset"].isin(held)]
    rng = np.random.RandomState(config.RANDOM_SEED)
    tr, va = [], []
    for _, g in src[["dataset", "cell_id"]].drop_duplicates().groupby("dataset"):
        ids = g["cell_id"].tolist()
        rng.shuffle(ids)
        n = max(1, round(len(ids) * 0.15))
        va += ids[:n]
        tr += ids[n:]
    return src, set(tr), set(va)


def external_windows(name):
    """All windows of an external dataset in SOH units, each cell in time order, and each cell's
    first-window roughness."""
    P = dict(np.load(os.path.join(O, EXTERNAL[name]), allow_pickle=True))
    order = np.lexsort((P["cycle"], P["cell"]))
    x, y, cell = P["x"][order].astype(np.float32), P["y"][order], P["cell"][order]
    noise = {c: float(np.mean(np.abs(np.diff(x[np.flatnonzero(cell == c)[0]])))) for c in np.unique(cell)}
    return x, y, cell, noise


def run(df, group, seed):
    lab, ext = GROUPS[group]
    paths = {d: os.path.join(O, f"loco_{group}_{d}_seed{seed}.npz") for d in lab + ext}
    if all(os.path.exists(p) for p in paths.values()):
        return
    t0 = time.time()
    torch.manual_seed(seed)
    gen = torch.Generator(device=DEV)
    gen.manual_seed(seed)
    src, tr, va = source_split(df, lab)
    stats = src[src.cell_id.isin(tr)].groupby("dataset")["soh"].agg(["mean", "std"])
    mu, sd = float(stats["mean"].mean()), float(stats["std"].mean())
    t = lambda a: torch.tensor(a, device=DEV)  # noqa: E731
    Xs, ys = windows(src, tr, mu, sd)[:2]
    Xv, yv, labv, cellv, _ = windows(src, va, mu, sd)
    model = build_model("full").to(DEV)
    fit(model, t(Xs), t(ys), t(Xv), t(yv), config.LEARNING_RATE, config.NUM_EPOCHS, config.PATIENCE, gen,
        f"LOCO {group} {seed}")
    predict = lambda X: mc_dropout_predict(model, t(X))[0].cpu().numpy() * sd + mu  # noqa: E731
    common = {"y_v": yv * sd + mu, "source_v": predict(Xv), "lab_v": labv, "cell_v": cellv, "mu": mu, "sd": sd}
    for d in lab:
        tgt = df[df["dataset"] == d]
        Xa, ya, _, cella, _ = windows(tgt, set(tgt.cell_id), mu, sd)
        np.savez(paths[d], y=ya * sd + mu, source=predict(Xa), cell=cella, **common)
    for d in ext:
        x, y, cell, _ = external_windows(d)
        np.savez(paths[d], y=y, source=predict(((x - mu) / sd)[..., None]), cell=cell, **common)
    print(f"[loco] {group} seed {seed} done in {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    a = ap.parse_args()
    df = pd.read_pickle(os.path.join(config.CACHE_DIR, "soh_table.pkl"))
    for s in a.seeds:
        for g in GROUPS:
            run(df, g, s)
    noise = first_noise_by_cell()
    for d in EXTERNAL:
        noise.update(external_windows(d)[3])
    res = {}
    for g, (lab, ext) in GROUPS.items():
        res[g] = {}
        for d in lab + ext:
            runs = [one(np.load(os.path.join(O, f"loco_{g}_{d}_seed{s}.npz"), allow_pickle=True), noise) for s in a.seeds]
            r = average(runs)
            r["margin"] = float(np.mean([x["margin"] for x in runs]))
            r["external"] = d in ext
            r["coverage_by_seed"] = {m: [x[m]["coverage"] for x in runs] for m in METHODS}
            res[g][d] = r
    # the same datasets under leave-one-DATASET-out (noise_start_online.json), for comparison
    lodo = json.load(open(os.path.join(O, "noise_start_online.json")))["per_dataset"]
    with open(os.path.join(O, "loco_transfer.json"), "w") as fh:
        json.dump({"groups": {g: {"lab": v[0], "external": v[1]} for g, v in GROUPS.items()}, "seeds": a.seeds,
                   "results": res, "lodo_noise_track": {d: lodo[d]["noise_track"]["coverage"] for d in lodo}}, fh, indent=1)
    for g, v in res.items():
        for d, r in v.items():
            print(f"{g:4s} {d:7s} " + " ".join(f"{m} {r[m]['coverage']:5.1f}" for m in METHODS),
                  f"first {r['noise_track']['first']:5.1f} IS/own {r['noise_track']['interval_score'] / r['own_cells']['interval_score']:.2f}",
                  f"LODO {lodo.get(d, {}).get('noise_track', {}).get('coverage', float('nan')):5.1f}")


if __name__ == "__main__":
    main()
