"""Recompute only the external part of review_round3.json (now with cell-bootstrap intervals).

The external rows of review_round3.py depend only on the saved external predictions, the frozen rule, and
the laboratory validation windows, so they can be refreshed without rerunning the laboratory part.
Output: the "external" entry of outputs/review_round3.json, replaced in place.
"""
import json
import os

import review_round3 as R3

P = os.path.join(R3.O, "review_round3.json")


def main():
    out = json.load(open(P))
    V = R3.lab_validation_x()
    new = {"HUST": R3.external("external_hust_predictions.npz", "external_validation.json", V),
           "Tongji": R3.external("external_tongji_predictions.npz", "external_validation_tongji.json", V)}
    for d, e in new.items():
        for k, v in e.items():
            old = out["external"][d][k]
            assert abs(old["coverage"] - v["coverage"]) < 1e-9, (d, k)  # same rows, only intervals added
        out["external"] = new
    with open(P, "w") as fh:
        json.dump(out, fh, indent=1)
    for d, e in new.items():
        print(d, {k: (round(v["coverage"], 1), round(v["lo"], 1), round(v["hi"], 1)) for k, v in e.items()})


if __name__ == "__main__":
    main()
