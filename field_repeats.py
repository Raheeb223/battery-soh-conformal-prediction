"""
Share of the fleet's labelled events whose capacity label repeats the previous one exactly (main split,
all vehicles), which favours persistence and lowers the fleet's apparent noise (paper, Section 3.2).

Output: outputs/field_repeats.json
Run:    python field_repeats.py      (after field_preprocessing.py)
"""
import json
import os

import numpy as np

import config

FIELD = ("EV1", "EV2")


def main():
    z = np.load(os.path.join(config.CACHE_DIR, "field_processed.npz"), allow_pickle=True)
    out = {}
    for d in FIELD:
        same, n = 0, 0
        for p in ("train", "val", "test"):
            m = z[f"lab_{p}"] == d
            same += int(np.sum(np.isclose(z[f"y_{p}"][m], z[f"X_{p}"][m][:, -1, 0])))
            n += int(m.sum())
        out[d] = {"windows": n, "repeat_share": 100 * same / n}
    with open(os.path.join(config.OUTPUT_DIR, "field_repeats.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(out)


if __name__ == "__main__":
    main()
