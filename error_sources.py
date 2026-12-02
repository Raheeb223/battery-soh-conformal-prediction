"""
Which windows make the error scale of a dataset large: smooth ageing or abrupt changes of the measured
capacity (change of current, rest, reference test, label noise)?

For every dataset (main model, test windows of the five splits; field: field model) and window t with the
last input value SOH_t and the target SOH_{t+1}, the one-step change is d = |SOH_{t+1} - SOH_t| and the
error is e. Reported per group, in SOH points and as the mean over splits:

  fade     : median over cells of the mean ageing per step, (SOH_first - SOH_last) / (n - 1);
  step     : mean d;
  ratio    : step / fade, how many steps of ageing one typical change is worth;
  q        : 90% quantile of e (the quantity a conformal half-width estimates);
  overlap  : share (%) of the largest 10% of the errors that lie among the largest 10% of the changes
             (10% would be expected if they were unrelated);
  jump_share : share (%) of the squared error that comes from the largest 10% of the changes;
  q_calm   : 90% quantile of e in the windows outside the largest 10% of the changes;
BIT's arbitrary-use cells change their charging current every few cycles; their windows are also split
into those whose target follows a change of current (d above 2 points) and the rest.

Output: outputs/error_sources.json
Run:    python error_sources.py
"""
import json
import os

import numpy as np

import config
from interval_metrics import DATASETS, FIELD, SPLITS, files, load

C, O = config.CACHE_DIR, config.OUTPUT_DIR


def stats(e, d, cell, x_first, y):
    """e: absolute errors, d: absolute one-step changes, x_first: first input value of each window (points)."""
    fade = []
    for c in np.unique(cell):
        i = np.where(cell == c)[0]
        n = len(i) + config.INPUT_WINDOW
        fade.append((x_first[i[0]] - y[i[-1]]) / (n - 1))
    k = max(1, int(round(0.1 * len(e))))
    big_e, big_d = set(np.argsort(-e)[:k]), np.argsort(-d)[:k]
    calm = np.setdiff1d(np.arange(len(e)), big_d)
    return {"fade": float(np.median(fade)), "step": float(d.mean()), "q": float(np.quantile(e, 0.9)),
            "overlap": 100 * len(big_e & set(big_d)) / k,
            "jump_share": 100 * float((e[big_d] ** 2).sum() / (e ** 2).sum()),
            "q_calm": float(np.quantile(e[calm], 0.9)) if len(calm) else None}


def arrays(s, field):
    sfx = "" if s == 42 else f"_split{s}"
    if field:
        z, t = load(f"{C}/field_processed{sfx}.npz"), load(f"{O}/field{sfx}_test.npz")
    else:
        z, t = load(files(s)[0]), load(files(s)[2])
    assert np.array_equal(z["y_test"], t["y_test"])
    std, mean = z["soh_std"].item(), z["soh_mean"].item()
    out = {}
    for d in (FIELD if field else DATASETS):
        m = z["lab_test"] == d
        if m.any():
            f = lambda a: 100 * (a * std[d] + mean[d])  # noqa: E731
            y, last, first = f(z["y_test"][m]), f(z["X_test"][m][:, -1, 0]), f(z["X_test"][m][:, 0, 0])
            out[d] = (np.abs(y - f(t["mean_pred"][m])), np.abs(y - last), z["cell_test"][m], first, y)
    return out


def main():
    acc, bit = {}, []
    for s in SPLITS:
        for field in (False, True):
            for d, a in arrays(s, field).items():
                acc.setdefault(d, []).append(stats(*a))
                if d == "BIT":
                    arb = np.array([str(c).endswith("arbitrary") for c in a[2]])
                    e, dd = a[0][arb], a[1][arb]
                    sw = dd > 2
                    bit.append({"switch_share": 100 * float(sw.mean()), "q_switch": float(np.quantile(e[sw], 0.9)),
                                "q_rest": float(np.quantile(e[~sw], 0.9)), "q_fixed": float(np.quantile(a[0][~arb], 0.9))})
    out = {d: {k: float(np.mean([v[k] for v in by if v[k] is not None])) for k in by[0]} for d, by in acc.items()}
    for d, v in out.items():
        v["ratio"] = v["step"] / v["fade"] if v["fade"] > 0 else None
    res = {"groups": out, "BIT_arbitrary": {k: float(np.mean([b[k] for b in bit])) for k in bit[0]}}
    with open(os.path.join(O, "error_sources.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    for d, v in out.items():
        print(f"{d:7s}", {k: (round(x, 3) if x is not None else None) for k, x in v.items()})
    print(res["BIT_arbitrary"])


if __name__ == "__main__":
    main()
