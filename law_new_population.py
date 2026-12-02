"""
How well the error-scale law can be expected to do on a population it has never seen.

The law was checked on nine populations (seven laboratory datasets and two vehicle fleets, each left out of
the fit in turn; transfer_law_robustness.py) and on two external datasets opened after it was fixed
(external_validation.py). Each population gives one error of the law (mean absolute error of the predicted
coverage, points) on transfers into a population the curve had not seen. With the populations taken as
exchangeable draws, two statements follow for the next population:
  order bound   : its error exceeds the largest of the n seen with probability at most 1/(n + 1)
                  (the conformal argument at the level of populations; no distribution assumed);
  normal bound  : a one-sided 90% prediction bound, mean + t_{0.9, n-1} * sd * sqrt(1 + 1/n), assuming the
                  per-population errors are roughly normal.
The same is reported for the error of simply assuming nominal 90% coverage, for comparison.

Output: outputs/law_new_population.json
Run:    python law_new_population.py      (after transfer_law_robustness.py and both external_validation runs)
"""
import json
import os

import numpy as np
from scipy import stats

import config

O = config.OUTPUT_DIR


def bounds(v):
    v = np.asarray(v, float)
    n = len(v)
    return {"n": n, "mean": float(v.mean()), "sd": float(v.std(ddof=1)), "min": float(v.min()),
            "max": float(v.max()), "order_bound_level": 100.0 * n / (n + 1),
            "normal_bound_90": float(v.mean() + stats.t.ppf(0.9, n - 1) * v.std(ddof=1) * np.sqrt(1 + 1 / n))}


def main():
    rob = json.load(open(os.path.join(O, "transfer_law_robustness.json")))
    per = {p: v["mae"] for p, v in rob["law"]["per_population"].items()}
    r2 = {p: v["r2"] for p, v in rob["law"]["per_population"].items()}
    nominal = {}
    for name, f in (("HUST", "external_validation.json"), ("Tongji", "external_validation_tongji.json")):
        L = json.load(open(os.path.join(O, f)))["summary"]["law"]
        per[name] = L["mae_law"]
        nominal[name] = L["mae_nominal"]
    out = {"per_population_mae": per, "per_population_r2": r2, "law": bounds(list(per.values())),
           "worst": max(per, key=per.get), "best": min(per, key=per.get),
           "laboratory_and_fleet_only": bounds([per[p] for p in r2]),
           "nominal_external": nominal}
    with open(os.path.join(O, "law_new_population.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print({p: round(v, 1) for p, v in per.items()})
    print("law", {k: round(v, 2) if isinstance(v, float) else v for k, v in out["law"].items()},
          "worst", out["worst"])
    print("lab+fleet", {k: round(v, 2) if isinstance(v, float) else v
                        for k, v in out["laboratory_and_fleet_only"].items()})


if __name__ == "__main__":
    main()
