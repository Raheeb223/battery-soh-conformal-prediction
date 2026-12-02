"""
Freeze the label-free calibration rule before any external dataset is opened.

Fits log q90 = a + b log noise on all nine groups of the main split (seven laboratory datasets, two
vehicle manufacturers) together with the guard margin (largest leave-one-group-out factor), and writes
them with a UTC timestamp and a SHA-256 of the content to outputs/label_free_law_frozen.json. The file
is never overwritten: external_validation.py reads it and must not refit anything, so the external
test is a prediction made before its data were seen.

Run: python freeze_label_free_law.py      (after label_free_transfer.py)
"""
import datetime
import hashlib
import json
import os
import sys

import numpy as np

import config
from interval_metrics import fsq
from label_free_transfer import fit, split_groups

PATH = os.path.join(config.OUTPUT_DIR, "label_free_law_frozen.json")


def main():
    if os.path.exists(PATH):
        sys.exit(f"{PATH} exists; the frozen rule is not refitted.")
    G = split_groups(42)
    names = list(G)
    noise = np.array([G[g][0] for g in names])
    q = np.array([fsq(G[g][1]) for g in names])
    coef, margin = fit(noise, q)
    law = {"groups": names, "noise": noise.tolist(), "q90": q.tolist(), "intercept": float(coef[1]),
           "slope": float(coef[0]), "guard_margin": margin, "units": "SOH fraction",
           "noise_definition": "mean |SOH(k+1)-SOH(k)| over the input windows (20 past cycles)",
           "frozen_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    body = json.dumps(law, sort_keys=True)
    law["sha256"] = hashlib.sha256(body.encode()).hexdigest()
    with open(PATH, "w") as fh:
        json.dump(law, fh, indent=1)
    print(json.dumps(law, indent=1))


if __name__ == "__main__":
    main()
