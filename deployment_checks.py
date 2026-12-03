"""
Four checks of what the protocol needs and costs in use, on the populations of noise_start_online.py
(the seven laboratory datasets, each left out of training, all cells, three seeds) and of
external_validation.py (HUST, Tongji: the test cells of split 0), and on the fleet.

  sparse   : the online update needs the measured SOH after a forecast. Here it is measured only after
             every k-th forecast (k = 1, 5, 10, 25, 50; never), as when capacity is known only from
             occasional full charges or reference tests. The half-width is still used at every forecast;
             the update takes a step only when an outcome arrives, with the step size set from the last W
             measured errors. k = 1 is the protocol (identical to online_calibration.run_cell).
  range    : the noise rule extrapolates when a cell's history noise lies below the noise of every
             population the rule was fitted on. This flag needs no outcome. Reported: the share of cells
             flagged, and the coverage of the rule WITHOUT its margin (fixed, and with the update) for
             flagged and unflagged cells.
  start-up : over-coverage of the protocol comes from the guarded start, which the update removes only
             as a cell's own errors arrive. Coverage and half-width over the own-cell half-width by the
             number of forecasts the cell has had (bins), and per dataset the coverage after the first
             100 forecasts and the share of forecasts that come later.
  fleet    : a fleet label that repeats the previous one exactly (a zero step) lowers the history noise
             and the error. Per manufacturer (field model, five vehicle-level splits; laboratory model on
             the main split): the history noise with and without the zero steps, the own quantile with
             and without repeated targets, and the coverage of the laboratory pooled quantile and of the
             fleet's own quantile on all test events and on those whose label is not a repeat.

Output: outputs/deployment_checks.json
Run:    python deployment_checks.py      (CPU; after noise_start_online.py, external_validation.py, field_check.py)
"""
import glob
import json
import os
import re

import numpy as np

import config
from interval_metrics import ALPHA, FIELD, SPLITS, fsq, load
from label_free_transfer import fit
from noise_start_online import first_noise_by_cell
from online_calibration import ETA, W, run_cell

O, C = config.OUTPUT_DIR, config.CACHE_DIR
SPARSE = (1, 5, 10, 25, 50, 0)            # 0: never updated
BINS = (0, 20, 50, 100, 200, 500, 10 ** 9)
LATE = 100


def track(s, q0, every):
    """Half-widths of quantile tracking when the outcome is measured after every `every`-th forecast only."""
    q, qt, seen = np.empty(len(s)), q0, []
    for t in range(len(s)):
        q[t] = qt
        if every and (t + 1) % every == 0:
            seen.append(s[t])
            qt = max(0.0, qt + ETA * max(seen[-W:]) * ((s[t] > qt) - ALPHA))
    return q


def coverage(err, q):
    return 100.0 * float(np.mean(np.concatenate([err[c] <= q[c] for c in err])))


def width_ratio(q, q_own):
    return float(np.mean(np.concatenate(list(q.values()))) / np.mean(np.concatenate(list(q_own.values()))))


def population(err, start, free, own, noise, low):
    """err/start/free/own/noise: per cell; low: smallest noise of the populations the rule was fitted on."""
    cells = list(err)
    qo = {c: np.full(len(err[c]), own[c]) for c in cells}
    out = {"n_cells": len(cells), "sparse": {}}
    for k in SPARSE:
        q = {c: track(err[c], start[c], k) for c in cells}
        out["sparse"][str(k)] = {"coverage": coverage(err, q), "width_over_own": width_ratio(q, qo)}
    flag = {c: noise[c] < low for c in cells}
    fixed = {c: np.full(len(err[c]), free[c]) for c in cells}
    upd = {c: track(err[c], free[c], 1) for c in cells}
    out["range"] = {"flagged_share": 100.0 * float(np.mean(list(flag.values())))}
    for name, sel in (("flagged", [c for c in cells if flag[c]]), ("in_range", [c for c in cells if not flag[c]])):
        if sel:
            e = {c: err[c] for c in sel}
            out["range"][name] = {"cells": len(sel), "free_fixed": coverage(e, {c: fixed[c] for c in sel}),
                                  "free_updated": coverage(e, {c: upd[c] for c in sel})}
    prot = {c: track(err[c], start[c], 1) for c in cells}
    hit = {c: (err[c] <= prot[c]).astype(float) for c in cells}
    rel = {c: prot[c] / own[c] if own[c] > 0 else np.full(len(err[c]), np.nan) for c in cells}
    pos = np.concatenate([np.arange(len(err[c])) for c in cells])
    h, r = np.concatenate([hit[c] for c in cells]), np.concatenate([rel[c] for c in cells])
    out["startup"] = {}
    for a, b in zip(BINS[:-1], BINS[1:]):
        m = (pos >= a) & (pos < b)
        if m.any():
            out["startup"][f"{a}-{b}"] = {"coverage": 100 * float(h[m].mean()), "width_over_own": float(np.nanmedian(r[m])),
                                          "share": 100 * float(m.mean())}
    late = pos >= LATE
    out["late"] = {"coverage": 100 * float(h[late].mean()) if late.any() else None, "share": 100 * float(late.mean()),
                   "width_over_own": float(np.nanmedian(r[late])) if late.any() else None}
    return out


def laboratory():
    noise, runs = first_noise_by_cell(), {}
    for f in sorted(glob.glob(f"{O}/transfer_*_seed*.npz")):
        m = re.search(r"transfer_([A-Za-z]+)_seed(\d+)", os.path.basename(f))
        if m is None or os.path.basename(f).startswith("transfer_da_"):
            continue
        z = load(f)
        r, cell = np.abs(z["y"].astype(float) - z["source"].astype(float)), z["cell"]
        rs, lab_v, cell_v = np.abs(z["y_v"] - z["source_v"]), z["lab_v"], z["cell_v"]
        groups = list(np.unique(lab_v))
        nz = np.array([np.mean([noise[c] for c in np.unique(cell_v[lab_v == g])]) for g in groups])
        coef, margin = fit(nz, np.array([fsq(rs[lab_v == g]) for g in groups]))
        cells = list(dict.fromkeys(cell))
        free = {c: float(np.exp(np.polyval(coef, np.log(noise[c])))) for c in cells}
        start = {c: margin * free[c] for c in cells}
        own = {c: fsq(r[cell != c]) for c in cells} if len(cells) > 1 else {c: fsq(r) for c in cells}
        err = {c: r[cell == c] for c in cells}
        # sanity: k = 1 is the protocol of online_calibration.py
        c0 = cells[0]
        assert np.allclose(track(err[c0], start[c0], 1), run_cell(err[c0], start[c0])["tracking"])
        runs.setdefault(m[1], []).append(population(err, start, free, own, {c: noise[c] for c in cells}, float(nz.min())))
    return {d: average(v) for d, v in runs.items()}


def average(runs):
    """Mean over seeds of every number (structure of the first run)."""
    def walk(xs):
        if isinstance(xs[0], dict):
            return {k: walk([x[k] for x in xs if k in x]) for k in xs[0]}
        v = [x for x in xs if x is not None]
        return float(np.mean(v)) if v else None
    return walk(runs)


def external(pred_file, result_file):
    P = dict(np.load(os.path.join(O, pred_file), allow_pickle=True))
    x0 = json.load(open(os.path.join(O, result_file)))["runs"][0]
    law = json.load(open(os.path.join(O, "label_free_law_frozen.json")))
    cells = np.unique(P["cell"])
    test0 = np.random.default_rng(0).permutation(cells)[len(cells) // 2:]   # split 0, as in external_validation.py
    k = np.isin(P["cell"], test0)
    order = np.lexsort((P["cycle"][k], P["cell"][k]))
    y, pred, cell = (P[a][k][order].astype(float) if a != "cell" else P[a][k][order] for a in ("y", "pred", "cell"))
    r = np.abs(y - pred)
    cs = list(dict.fromkeys(cell))
    err = {c: r[cell == c] for c in cs}
    return population(err, {c: x0["q_label_free"] * law["guard_margin"] for c in cs}, {c: x0["q_label_free"] for c in cs},
                      {c: x0["q_own"] for c in cs}, {c: x0["noise"] for c in cs}, float(min(law["noise"])))


def summary(per):
    out = {"sparse": {}}
    for k in SPARSE:
        cov = [per[d]["sparse"][str(k)]["coverage"] for d in per]
        wid = [per[d]["sparse"][str(k)]["width_over_own"] for d in per]
        out["sparse"][str(k)] = {"coverage": float(np.mean(cov)), "min": float(np.min(cov)), "max": float(np.max(cov)),
                                 "n_at_least_90": int(sum(c >= 89.95 for c in cov)),
                                 "width_over_own": float(np.exp(np.mean(np.log(wid))))}
    bins = [f"{a}-{b}" for a, b in zip(BINS[:-1], BINS[1:])]
    out["startup"] = {b: {key: float(np.mean([per[d]["startup"][b][key] for d in per if b in per[d]["startup"]]))
                          for key in ("coverage", "width_over_own")} | {"n_populations": sum(b in per[d]["startup"] for d in per)}
                      for b in bins if any(b in per[d]["startup"] for d in per)}
    late = [d for d in per if per[d]["late"]["coverage"] is not None]
    out["late"] = {"populations": late, "min": float(min(per[d]["late"]["coverage"] for d in late)),
                   "max": float(max(per[d]["late"]["coverage"] for d in late))}
    return out


def fleet():
    """Repeated labels in the fleet: noise, own quantile, and coverage with and without them."""
    out = {d: {"split": []} for d in FIELD}
    for s in SPLITS:
        sfx = "" if s == 42 else f"_split{s}"
        z = load(f"{C}/field_processed{sfx}.npz")
        val, test = load(f"{O}/field{sfx}_val.npz"), load(f"{O}/field{sfx}_test.npz")
        assert np.array_equal(val["y_val"], z["y_val"]) and np.array_equal(test["y_test"], z["y_test"])
        std = z["soh_std"].item()
        for d in FIELD:
            mv, mt = z["lab_val"] == d, z["lab_test"] == d
            X = z["X_val"][mv][:, :, 0] * std[d]
            step = np.abs(np.diff(X, axis=1)).ravel()
            rep_v = np.isclose(z["y_val"][mv], z["X_val"][mv][:, -1, 0])
            rep_t = np.isclose(z["y_test"][mt], z["X_test"][mt][:, -1, 0])
            rv = np.abs(val["y_val"][mv] - val["mean_pred"][mv]) * std[d]
            rt = np.abs(test["y_test"][mt] - test["mean_pred"][mt]) * std[d]
            q_all, q_new = fsq(rv), fsq(rv[~rep_v])
            out[d]["split"].append({
                "repeat_share_test": 100 * float(rep_t.mean()), "zero_step_share": 100 * float(np.mean(step == 0)),
                "noise_all": float(step.mean()), "noise_nonzero": float(step[step > 0].mean()),
                "q_all": q_all, "q_nonrepeat": q_new,
                "own_cov_all": 100 * float(np.mean(rt <= q_all)), "own_cov_nonrepeat": 100 * float(np.mean(rt[~rep_t] <= q_all)),
                "own_cov_repeat": 100 * float(np.mean(rt[rep_t] <= q_all)),
                "own_nonrepeat_cov_nonrepeat": 100 * float(np.mean(rt[~rep_t] <= q_new))})
    for d in FIELD:
        out[d]["mean"] = {k: float(np.mean([v[k] for v in out[d]["split"]])) for k in out[d]["split"][0]}
        out[d]["mean"]["noise_ratio"] = out[d]["mean"]["noise_nonzero"] / out[d]["mean"]["noise_all"]
        out[d]["mean"]["q_ratio"] = out[d]["mean"]["q_nonrepeat"] / out[d]["mean"]["q_all"]
    # laboratory model on the main split's test vehicles with the laboratory pooled quantile, exactly as in
    # field_target_free.py (same predictions; checked against its stored coverage)
    z = load(f"{C}/field_processed.npz")
    rt, q_soh = lab_model_test_errors(z)
    ft = json.load(open(os.path.join(O, "field_target_free.json")))["per_manufacturer"]
    for d in FIELD:
        mt = z["lab_test"] == d
        rep = np.isclose(z["y_test"][mt], z["X_test"][mt][:, -1, 0])
        cov = 100 * float(np.mean(rt[mt] <= q_soh))
        assert abs(cov - ft[d]["lab_quantile"]["coverage"]) < 1e-6, (d, cov)
        out[d]["lab_pooled"] = {"all": cov, "nonrepeat": 100 * float(np.mean(rt[mt][~rep] <= q_soh))}
    return out


def lab_model_test_errors(z):
    """Absolute errors (SOH fraction) of the main laboratory model on the fleet's test events and the
    laboratory pooled quantile, computed as in field_target_free.py (same seed and order)."""
    import torch
    from model import build_model, mc_dropout_predict
    torch.set_num_threads(4)
    fm, fs = z["soh_mean"].item(), z["soh_std"].item()
    lab = load(f"{C}/processed.npz")
    lm, ls = lab["soh_mean"].item(), lab["soh_std"].item()
    mu, sd = float(np.mean(list(lm.values()))), float(np.mean(list(ls.values())))
    v = load(f"{O}/conformal_groupwise_predictions_val.npz")
    q_soh = fsq(np.abs(v["y_val"] - v["mean_pred"]) * np.array([ls[d] for d in v["lab_val"]]))
    model = build_model("full")
    model.load_state_dict(torch.load(f"{O}/conformal_groupwise_model.pt", map_location="cpu", weights_only=True))
    torch.manual_seed(0)
    err = {}
    for p in ("val", "test"):
        m = np.array([fm[d] for d in z[f"lab_{p}"]])
        s = np.array([fs[d] for d in z[f"lab_{p}"]])
        X = (z[f"X_{p}"][:, :, 0] * s[:, None] + m[:, None] - mu) / sd
        y = z[f"y_{p}"] * s + m
        pred = mc_dropout_predict(model, torch.tensor(X[..., None].astype(np.float32)), batch_size=2048)[0].numpy()
        err[p] = np.abs(y - (pred * sd + mu))
    return err["test"], q_soh


def main():
    lab = laboratory()
    ext = {"HUST": external("external_hust_predictions.npz", "external_validation.json"),
           "Tongji": external("external_tongji_predictions.npz", "external_validation_tongji.json")}
    out = {"sparse_every": list(SPARSE), "bins": list(BINS), "late_after": LATE, "per_population": {**lab, **ext},
           "laboratory": summary(lab), "fleet": fleet()}
    # cells flagged by the range check, pooled over all nine populations
    fl = [(v["range"]["flagged"]["cells"], v["range"]["flagged"]["free_fixed"], v["range"]["flagged"]["free_updated"])
          for v in out["per_population"].values() if "flagged" in v["range"]]
    ir = [(v["range"]["in_range"]["cells"], v["range"]["in_range"]["free_fixed"], v["range"]["in_range"]["free_updated"])
          for v in out["per_population"].values() if "in_range" in v["range"]]
    out["range_pooled"] = {name: {"cells": float(sum(a for a, _, _ in g)),
                                  "free_fixed": float(np.average([b for _, b, _ in g], weights=[a for a, _, _ in g])),
                                  "free_updated": float(np.average([c for _, _, c in g], weights=[a for a, _, _ in g]))}
                           for name, g in (("flagged", fl), ("in_range", ir)) if g}
    with open(os.path.join(O, "deployment_checks.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("sparse (lab):", {k: {a: round(b, 2) for a, b in v.items()} for k, v in out["laboratory"]["sparse"].items()})
    for d in ext:
        print(d, {k: round(v["coverage"], 1) for k, v in ext[d]["sparse"].items()})
    print("startup:", {k: {a: round(b, 2) for a, b in v.items()} for k, v in out["laboratory"]["startup"].items()})
    for d, v in out["per_population"].items():
        print(f"{d:7s} late {v['late']}  range {v['range']}")
    print("range pooled:", out["range_pooled"])
    for d in FIELD:
        print(d, {k: round(x, 4) for k, x in out["fleet"][d]["mean"].items()}, out["fleet"][d]["lab_pooled"])


if __name__ == "__main__":
    main()
