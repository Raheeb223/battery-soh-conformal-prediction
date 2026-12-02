"""
Controlled simulation of the error-scale law, where the true error distributions are known.

Synthetic cells: SOH(k) = 1 - a k^p (smooth fade, a and p drawn per cell) plus i.i.d. measurement
noise of scale sigma_g that is shared by the cells of a group g. The predictor is fixed and needs no
training: the next value is the last value plus the mean step of the 20-cycle window (a drift-corrected
persistence forecast). Each group has 40 cells: 20 for calibration, 20 for test.

Experiments
  A  shared error shape (Gaussian noise, 12 groups, sigma over two decades): coverage of every
     transferred 90% quantile (all ordered pairs) against the theory for a shared shape,
     G(rho) = P(|e| <= rho q_B) estimated from the pooled scaled errors, and against 2 Phi(1.645 rho) - 1;
     and the log-log slope of q_g on the history noise.
  B  different error shapes (half the groups Student-t with 3 degrees of freedom, scaled to the same
     standard deviation): the same comparison, to show how much the law degrades when shapes differ.
  C  predictor error the history cannot show: the forecast gets an extra independent error of scale
     tau (a predictor that does not fit the target, as the laboratory model on HUST, where it is no
     better than persistence). The history-noise rule is fitted on groups with tau = 0 and applied to
     groups with tau / sigma from 0 to 4. Set up after the external HUST result (external_validation.py)
     to explain it; it is an explanation of a precondition, not a test.

Output: outputs/simulation_scale_law.json
Run:    python simulation_scale_law.py      (CPU, about a minute)
"""
import json
import os

import numpy as np
from scipy.stats import norm, spearmanr

import config

W, N_CELLS, N_CYC, ALPHA = 20, 40, 600, 0.1
rng = np.random.default_rng(2026)


def fsq(r):
    n = len(r)
    return float(np.quantile(r, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n)))


def group(sigma, shape="gauss", p_range=(1.0, 1.3), tau=0.0):
    """Absolute errors and history noise of one group's calibration and test cells."""
    out = {"cal": [], "test": [], "noise": []}
    k = np.arange(1, N_CYC + 1)
    for c in range(N_CELLS):
        p = rng.uniform(*p_range)
        a = 0.2 / N_CYC ** p * rng.uniform(0.7, 1.3)
        clean = 1 - a * k ** p
        e = rng.standard_normal(N_CYC) if shape == "gauss" else rng.standard_t(3, N_CYC) / np.sqrt(3.0)
        soh = clean + sigma * e
        X = np.lib.stride_tricks.sliding_window_view(soh[:-1], W)
        y = soh[W:]
        pred = X[:, -1] + (X[:, -1] - X[:, 0]) / (W - 1) + tau * rng.standard_normal(len(y))
        r = np.abs(y - pred)
        out["cal" if c < N_CELLS // 2 else "test"].append(r)
        out["noise"].append(np.mean(np.abs(np.diff(X, axis=1))))
    return {"cal": np.concatenate(out["cal"]), "test": np.concatenate(out["test"]),
            "noise": float(np.mean(out["noise"]))}


def law_check(groups):
    q = [fsq(g["cal"]) for g in groups]
    scaled = np.sort(np.concatenate([g["test"] / qq for g, qq in zip(groups, q)]))
    pairs = []
    for i, a in enumerate(groups):
        for j, b in enumerate(groups):
            if i != j:
                rho = q[i] / q[j]
                cov = 100 * float(np.mean(b["test"] <= q[i]))
                emp = 100 * float(np.searchsorted(scaled, rho, side="right") / len(scaled))
                pairs.append((rho, cov, emp, 100 * (2 * norm.cdf(norm.ppf(1 - ALPHA / 2) * rho) - 1)))
    P = np.array(pairs)
    return {"n_pairs": len(P), "mae_law": float(np.mean(np.abs(P[:, 1] - P[:, 2]))),
            "mae_gauss_theory": float(np.mean(np.abs(P[:, 1] - P[:, 3]))),
            "mae_nominal": float(np.mean(np.abs(P[:, 1] - 90))),
            "spearman": float(spearmanr(np.log(P[:, 0]), P[:, 1])[0]),
            "coverage_range": [float(P[:, 1].min()), float(P[:, 1].max())]}


def noise_slope(groups):
    x = np.log([g["noise"] for g in groups])
    y = np.log([fsq(g["cal"]) for g in groups])
    b = np.polyfit(x, y, 1)
    return {"slope": float(b[0]), "r2": float(1 - np.sum((y - np.polyval(b, x)) ** 2) / np.sum((y - y.mean()) ** 2))}


def main():
    sig = np.exp(np.linspace(np.log(2e-4), np.log(2e-2), 12))
    A = [group(s) for s in sig]
    B = [group(s, "t" if i % 2 else "gauss") for i, s in enumerate(sig)]
    out = {"A_shared_shape": {**law_check(A), "noise_scale": noise_slope(A)},
           "B_mixed_shapes": {**law_check(B), "noise_scale": noise_slope(B)}}
    # C: rule fitted on tau = 0 groups, applied to groups whose predictor adds error of scale tau
    fitset = [group(x) for x in np.exp(np.linspace(np.log(2e-4), np.log(2e-2), 8))]
    x = np.log([g["noise"] for g in fitset])
    y = np.log([fsq(g["cal"]) for g in fitset])
    b = np.polyfit(x, y, 1)
    margin = float(np.exp(max(abs(np.polyval(np.polyfit(np.delete(x, i), np.delete(y, i), 1), x[i]) - y[i])
                              for i in range(len(x)))))
    C = []
    for ratio in (0.0, 0.5, 1.0, 2.0, 4.0):
        sig = 1e-3
        g = group(sig, tau=ratio * sig)
        qh = float(np.exp(np.polyval(b, np.log(g["noise"]))))
        C.append({"tau_over_sigma": ratio, "q_own": fsq(g["cal"]), "q_rule": qh,
                  "cov_rule": 100 * float(np.mean(g["test"] <= qh)),
                  "cov_guarded": 100 * float(np.mean(g["test"] <= qh * max(margin, 1.0))),
                  "width_ratio": qh / fsq(g["cal"])})
    out["C_hidden_model_error"] = {"fit_slope": float(b[0]), "margin": margin, "cases": C}
    with open(os.path.join(config.OUTPUT_DIR, "simulation_scale_law.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    for k in ("A_shared_shape", "B_mixed_shapes"):
        print(k, {a: (round(v, 3) if isinstance(v, float) else v) for a, v in out[k].items()})
    print("C fit slope", round(b[0], 3), "margin", round(margin, 2))
    for c in C:
        print({a: round(v, 6) for a, v in c.items()})


if __name__ == "__main__":
    main()
