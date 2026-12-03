"""
Cost model of the threshold decisions and the break-even cost ratios (round 11).

Two sources, one comparison: when is the roughness start with the online update (noise_track) cheaper than
another way of setting the half-width?

(1) Forecast counts (Figure "decision-cost" of the paper, review_round5.py): cost per crossing cell
        r * late share + median share of the cell's pre-crossing forecasts given up,
    late shares and medians from decision_consequences.json. Written here with every input, so the figure's
    break-even ratios can be reproduced from one table.

(2) Capacity throughput (decision_energy.py's per-cell records, the same populations, half-widths, seeds and
    rule). In units of one cell replacement and with v the value of a cell's whole pre-crossing throughput
    (r* scales with v; v = 1 below):
        late crossing cell        : r          (missed-threshold risk: operation past the limit)
        early crossing cell       : v * f      (f: share of its pre-crossing EFC forgone)
        healthy cell acted on     : v * g      (g: share of its recorded EFC after the action; "all cells" only)
    Every crossing cell is replaced once in any case, so that cost is common and cancels. Two variants:
    "crossing" (per crossing cell, the analogue of (1)) and "all cells" (per cell, healthy cells included).
    Break-even r* = (F_protocol - F_other) / (L_other - L_protocol), F the mean early cost and L the late
    share, both equal-weight means over the populations with at least MIN_CROSS crossing cells. 95% interval:
    paired whole-cell bootstrap (the same resampled cells for every method; populations independently).
    r* is the smallest ratio above which the protocol is cheaper for every larger r: 0 if it is never dearer,
    inf if it has more late cells. The external block (two populations, a few late cells) is kept in the
    output for completeness; its late shares differ by at most one cell, so its ratios are not interpreted.

A simulation on measured capacity trajectories: no price, voltage fade, efficiency or downtime is modelled,
and nothing here is a measured saving.

Output: outputs/decision_cost_model.json
Run:    python decision_cost_model.py      (CPU; inputs as decision_energy.py)
"""
import json
import os

import numpy as np

import config
from decision_consequences import METHODS, MIN_CROSS, THRESHOLDS
from decision_energy import cycles_by_cell, external, laboratory
from noise_start_online import first_noise_by_cell

O = config.OUTPUT_DIR
B = 1000
REF = "noise_track"
OTHERS = ("point", "pooled_fixed", "pooled_track", "noise_fixed", "own_cells")


def break_even(fp, lp, fo, lo):
    """Smallest r above which the protocol is cheaper at every larger r: 0 if it is never dearer, inf if it
    has more late cells (then it can be cheaper only below some r, never for all large r)."""
    num, den = fp - fo, lo - lp
    if den > 0:
        return max(num / den, 0.0)
    if den == 0:
        return 0.0 if num <= 0 else float("inf")
    return float("inf")


def forecast_counts():
    D = json.load(open(os.path.join(O, "decision_consequences.json")))["laboratory"]
    out = {}
    for t in THRESHOLDS:
        v = D[t]
        late = {m: float(v[m]["late_cells"]) for m in METHODS}
        lost = {m: float(v[m]["early_life_lost"]) for m in METHODS}
        out[t] = {"late": late, "given_up": lost,
                  "break_even": {m: break_even(lost[REF], late[REF], lost[m], late[m]) for m in OTHERS}}
    return out


def arrays(rows):
    cross = np.array([r["cross"] for r in rows], bool)
    late = np.array([r["cross"] and r["late"] for r in rows], float)
    f = np.array([r["lost"] / 100 if r["cross"] else 0.0 for r in rows])
    g = np.array([0.0 if r["cross"] else r["hlost"] / 100 for r in rows])
    return cross, late, f, g


def pop_stats(A, idx):
    """Mean over seeds of (L_cross, F_cross, L_all, F_all) for the cells idx."""
    s = []
    for cross, late, f, g in A:
        c, n = cross[idx].sum(), len(idx)
        if c == 0:
            return None
        s.append((late[idx].sum() / c, f[idx].sum() / c, late[idx].sum() / n, (f[idx].sum() + g[idx].sum()) / n))
    return np.mean(s, axis=0)


def summarise(per, rng):
    out = {}
    for t in THRESHOLDS:
        use = [d for d in per if np.mean([arrays(r)[0].sum() for r in per[d][t][REF]]) >= MIN_CROSS]
        A = {d: {m: [arrays(r) for r in per[d][t][m]] for m in METHODS} for d in use}
        n = {d: len(per[d][t][REF][0]) for d in use}
        full = {m: np.mean([pop_stats(A[d][m], np.arange(n[d])) for d in use], axis=0) for m in METHODS}
        boots = {m: [] for m in METHODS}
        for _ in range(B):
            idx = {d: rng.integers(0, n[d], n[d]) for d in use}
            st = {m: [pop_stats(A[d][m], idx[d]) for d in use] for m in METHODS}
            if any(x is None for m in METHODS for x in st[m]):
                continue
            for m in METHODS:
                boots[m].append(np.mean(st[m], axis=0))
        res = {"populations": use, "n_boot": len(boots[REF]), "methods": {}}
        for m in METHODS:
            res["methods"][m] = {"late_cross": 100 * full[m][0], "forgone_cross": 100 * full[m][1],
                                 "late_all": 100 * full[m][2], "forgone_all": 100 * full[m][3]}
        res["break_even"] = {}
        for var, (li, fi) in (("crossing", (0, 1)), ("all_cells", (2, 3))):
            res["break_even"][var] = {}
            for m in OTHERS:
                est = break_even(full[REF][fi], full[REF][li], full[m][fi], full[m][li])
                bs = np.array([break_even(p[fi], p[li], o[fi], o[li]) for p, o in zip(boots[REF], boots[m])])
                res["break_even"][var][m] = {
                    "r_star": est,
                    "lo": float(np.quantile(bs, 0.025, method="inverted_cdf")),
                    "hi": float(np.quantile(bs, 0.975, method="inverted_cdf")),
                    "share_never": float(np.mean(np.isinf(bs))), "share_always": float(np.mean(bs == 0))}
        out[t] = res
    return out


def main():
    rng = np.random.default_rng(0)
    lab = laboratory(first_noise_by_cell(), cycles_by_cell())
    ext = {"HUST": external("external_hust_predictions.npz", "external_validation.json"),
           "Tongji": external("external_tongji_predictions.npz", "external_validation_tongji.json")}
    out = {"reference": REF, "min_cross": MIN_CROSS, "bootstrap": B, "value_of_service": 1.0,
           "forecast_counts": forecast_counts(), "throughput": {"laboratory": summarise(lab, rng)}}
    ext_res = summarise(ext, rng)
    out["throughput"]["external"] = ext_res
    with open(os.path.join(O, "decision_cost_model.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=lambda x: None)
    for t in THRESHOLDS:
        fc = out["forecast_counts"][t]["break_even"]
        print(f"\n{t} forecast counts r*: " + ", ".join(f"{m} {v:.2f}" for m, v in fc.items()))
        for g in ("laboratory", "external"):
            r = out["throughput"][g][t]
            print(f" {g} {r['populations']} boot {r['n_boot']}")
            for m, v in r["methods"].items():
                print(f"   {m:13s} " + " ".join(f"{k} {x:6.2f}" for k, x in v.items()))
            for var, d in r["break_even"].items():
                print(f"   r* {var:9s} " + "; ".join(f"{m} {v['r_star']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}]"
                                                    for m, v in d.items()))


if __name__ == "__main__":
    main()
